"""The object's mask in every frame, found with no clicking.

U^2-Net finds the object in a few frames, SAM 2 grows it to the whole object, and SAM 2 then follows it through the video.
"""
import cv2
import numpy as np

from .maskcheck import border_share
from .gpu import free_gpu

MODELS = {
    "tiny": "facebook/sam2.1-hiera-tiny",
    "small": "facebook/sam2.1-hiera-small",
    "base": "facebook/sam2.1-hiera-base-plus",
    "large": "facebook/sam2.1-hiera-large",
}


def largest_blob(mask):
    """Only the biggest blob of the mask."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask.astype(np.uint8)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == best).astype(np.uint8)


def keep_main_parts(mask, min_fraction=0.05):
    """Drop specks but keep every blob at least min_fraction of the biggest one."""
    # a petal or a leaf can look detached when a thin stem is hidden
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 2:
        return mask.astype(np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero(areas >= min_fraction * areas.max())
    return np.isin(labels, keep).astype(np.uint8)


def fill_holes(mask, max_fraction=0.01):
    """Fill small holes, which are network noise, but keep large ones."""
    # a ring or a mug handle has real holes, and the fit must see through them
    inv = (mask == 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, 4)
    h, w = mask.shape
    limit = max_fraction * max(int(mask.sum()), 1)
    out = mask.astype(np.uint8).copy()
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches_border = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches_border and area <= limit:
            out[labels == i] = 1
    return out


def _torch_device():
    """torch, the device and the number type: the GPU in 16 bit when there is one, else the CPU."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch, device, torch.bfloat16 if device == "cuda" else torch.float32


class VideoSegmenter:
    """SAM 2 following one object through the video."""

    def __init__(self, size="small"):
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        self.torch, self.device, self.dtype = _torch_device()
        self.model = Sam2VideoModel.from_pretrained(MODELS[size]).to(self.device, dtype=self.dtype).eval()
        self.processor = Sam2VideoProcessor.from_pretrained(MODELS[size])

    def __call__(self, images, prompt_frame, prompt_mask, log=print):
        """One mask per frame for the object given in the prompt frame."""
        torch = self.torch
        n = len(images)
        h, w = images[0].shape[:2]
        rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images]
        session = self.processor.init_video_session(
            video=rgb, inference_device=self.device, video_storage_device="cpu", dtype=self.dtype)
        m = largest_blob(prompt_mask)
        if m.sum() == 0:
            raise RuntimeError("no object found in the prompt frame")
        self.processor.add_inputs_to_inference_session(
            inference_session=session, frame_idx=prompt_frame, obj_ids=1, input_masks=m.astype(np.float32))

        masks = [None] * n
        with torch.inference_mode():
            for reverse in (False, True):          # forward from the prompt frame, then backward
                # SAM 2 keeps a memory of the frames before, so every mask is the same object
                for out in self.model.propagate_in_video_iterator(
                        session, start_frame_idx=prompt_frame, reverse=reverse):
                    m = self.processor.post_process_masks(
                        [out.pred_masks], original_sizes=[[h, w]], binarize=True)[0]
                    masks[out.frame_idx] = m[0, 0].cpu().numpy().astype(np.uint8)
                    done = sum(x is not None for x in masks)
                    if done % 10 == 0:
                        log(f"sam2 {done}/{n}")
        return [fill_holes(keep_main_parts(m)) if m is not None else np.zeros((h, w), np.uint8)
                for m in masks]


def interior_point(mask):
    """The pixel farthest from the mask's edge, a safe place to click."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(dist.argmax()), dist.shape)
    return float(x), float(y)


class WholeObject:
    """Grow a part U^2-Net found (a coloured cap on a white bottle) to the whole object with SAM 2."""

    def __init__(self, size="small"):
        from transformers import Sam2Model, Sam2Processor
        from transformers.utils import logging as hf_logging
        self.torch, self.device, self.dtype = _torch_device()
        level = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()          # the video checkpoint loads into the image model on purpose
        self.model = Sam2Model.from_pretrained(MODELS[size]).to(self.device, dtype=self.dtype).eval()
        hf_logging.set_verbosity(level)
        self.processor = Sam2Processor.from_pretrained(MODELS[size])

    def __call__(self, image, part, min_score=0.7, max_area=0.6):
        if part.sum() == 0:
            return part
        # one click gives three answers: a small part, a bigger part, the whole object
        levels, scores = self._levels(image, [interior_point(part)], [1])
        best = part.astype(bool)
        for m, s in sorted(zip(levels, scores), key=lambda x: x[0].sum()):
            covers = np.logical_and(m, part).sum() / part.sum()
            # confident, still holds the U^2-Net part, and not the whole background
            if s >= min_score and covers >= 0.8 and m.mean() <= max_area and m.sum() >= best.sum():
                best = m
        return fill_holes(keep_main_parts(best.astype(np.uint8)))

    def on_sheet(self, image, point, avoid, paper, printed, min_score=0.5, max_paper=0.6, max_print=0.5,
                 rounds=2, grow_score=0.25):
        """The object standing on the marker sheet, clicked at point, with the markers clicked as not this; or None."""
        h, w = image.shape[:2]
        inside = lambda m, p: m[min(int(p[1]), h - 1), min(int(p[0]), w - 1)]     # noqa: E731

        def answer(click, part=None):
            # the biggest answer that holds the click, no marker, not most of the paper and not the print
            levels, scores = self._levels(image, [click, *avoid], [1] + [0] * len(avoid))
            best = None
            for m, s in zip(levels, scores):
                if s < (min_score if part is None else grow_score) or not inside(m, click) or any(inside(m, p) for p in avoid):
                    continue
                if paper_share(m, paper) >= max_paper or print_share(m, printed) > max_print:
                    continue
                if part is not None and np.logical_and(m, part).sum() < 0.8 * part.sum():
                    continue
                if best is None or m.sum() > best.sum():
                    best = m
            return best

        best = answer(point)
        # the click is often on the edge and finds only a part (a handle, a rim), so it is grown by clicking
        # deep inside again; SAM 2 is unsure there (about 0.3), so growing accepts a lower score
        for _ in range(rounds if best is not None else 0):
            grown = answer(interior_point(best), part=best)
            if grown is None or grown.sum() <= best.sum():
                break
            best = grown
        return None if best is None else fill_holes(keep_main_parts(best.astype(np.uint8)))

    def _levels(self, image, points, labels):
        """SAM 2's three masks and their scores for clicks on one image."""
        pts = [[float(v) for v in p] for p in points]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, input_points=[[pts]], input_labels=[[labels]],
                                return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with self.torch.no_grad():
            out = self.model(**inputs, multimask_output=True)
        levels = self.processor.post_process_masks(out.pred_masks.float().cpu(), inputs["original_sizes"])[0][0]
        return levels.numpy() > 0, out.iou_scores.float().cpu().numpy().reshape(-1)


def sheet_view(image):
    """Where the marker sheet lies in the picture, from at least 2 of its markers, or None."""
    from . import measure
    corners, ids = measure.detect_markers(image)
    if ids is None:
        return None
    src, dst, centres = [], [], []
    half = measure.MARKER_MM / 2
    for c, i in zip(corners, ids.ravel()):
        if int(i) not in measure.SHEET_CENTRES:
            continue
        cx, cy = measure.SHEET_CENTRES[int(i)]
        src += [(cx - half, cy - half), (cx + half, cy - half), (cx + half, cy + half), (cx - half, cy + half)]
        dst += list(c[0])
        centres.append(c[0].mean(axis=0))
    if len(centres) < 2:
        return None
    # the homography maps the sheet's millimetres to pixels
    H, _ = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 3.0)
    return (H, centres) if H is not None else None


def sheet_mask(H, shape):
    """The sheet's area in the picture."""
    from .measure import SHEET_MM
    w, h = SHEET_MM
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    quad = cv2.perspectiveTransform(corners[None], H)[0]
    out = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(out, [np.round(quad).astype(np.int32)], 1)
    return out


def paper_share(mask, paper):
    """How much of the sheet the mask covers, from 0 to 1."""
    return float(np.logical_and(mask, paper).sum()) / max(int(paper.sum()), 1)


def print_mask(H, shape):
    """Where the sheet's own print (markers, check bar, text) is in the picture."""
    from .measure import SHEET_PRINT_MM
    out = np.zeros(shape[:2], np.uint8)
    for x0, y0, x1, y1 in SHEET_PRINT_MM:
        quad = cv2.perspectiveTransform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), H)[0]
        cv2.fillPoly(out, [np.round(quad).astype(np.int32)], 1)
    return out


def print_share(mask, printed):
    """How much of the mask is the sheet's own print; about 1 for a marker or the bar."""
    return float(np.logical_and(mask, printed).sum()) / max(int(np.count_nonzero(mask)), 1)


def standing_on_sheet(images, i, H, paper, printed, reach=6):
    """A pixel of frame i on the object standing on the sheet, or None."""
    d = sticking_up(images, i, H, paper, printed, reach)
    if d is None:
        return None
    y, x = np.unravel_index(int(d.argmax()), d.shape)
    return float(x), float(y)


def sticking_up(images, i, H, paper, printed, reach=6):
    """How much each pixel of frame i sticks up from the sheet, or None."""
    # the sheet is flat: frames before and after, warped onto frame i through it, line up there
    # but not where something sticks up, so what still differs is the object
    h, w = images[i].shape[:2]
    blur = lambda im: cv2.GaussianBlur(im, (5, 5), 0)           # noqa: E731
    target = blur(images[i])
    diffs = []
    for side in (-1, 1):
        for k in (2, 3, 1, 4, 5, reach):
            j = i + side * k
            if not 0 <= j < len(images):
                continue
            view = sheet_view(images[j])
            if view is None:
                continue
            M = H @ np.linalg.inv(view[0])
            warped = cv2.warpPerspective(blur(images[j]), M, (w, h))
            valid = cv2.warpPerspective(np.ones(images[j].shape[:2], np.uint8), M, (w, h))
            d = cv2.absdiff(warped, target).max(axis=2).astype(np.float32)
            d[valid == 0] = 0
            diffs.append(d)
            break
    if len(diffs) < 2:
        return None
    d = np.minimum(diffs[0], diffs[1])             # a ghost of the object is in only one of them
    keep = cv2.erode(paper, np.ones((15, 15), np.uint8)) * (1 - printed)   # not its edges or print
    d = cv2.GaussianBlur(d * keep, (0, 0), 9)
    return d if d.max() > 0 else None


class NoObjectOnSheet(RuntimeError):
    """The marker sheet is in the video, but nothing stands on it."""


class SheetGuard:
    """Keeps the marker sheet out of the object in the frames that may become the prompt."""

    def __init__(self, images, grow):
        self.images, self.grow = images, grow
        self.seen = self.kept = self.fixed = 0      # frames with the sheet, with an object, found again

    def empty_sheet(self, min_seen=3, min_share=1 / 3):
        """True when the sheet is seen often but an object on it rarely: an empty sheet."""
        return self.seen >= min_seen and self.kept < min_share * self.seen

    def __call__(self, i, mask):
        """The mask to use for frame i, or None when this frame cannot be the prompt."""
        image = self.images[i]
        view = sheet_view(image)
        if view is None:
            return mask                              # no sheet here: the frame is left as it is
        H, centres = view
        self.seen += 1
        paper, printed = sheet_mask(H, image.shape), print_mask(H, image.shape)
        h, w = mask.shape
        on_marker = any(mask[min(int(c[1]), h - 1), min(int(c[0]), w - 1)] for c in centres)
        if not on_marker and paper_share(mask, paper) < 0.6 and print_share(mask, printed) <= 0.5:
            self.kept += 1
            return mask                              # the object alone: fine as it is
        # the mask took the sheet, so the object is found again where something sticks up from it
        point = standing_on_sheet(self.images, i, H, paper, printed)
        if point is None:
            return None
        found = self.grow.on_sheet(image, point, centres, paper, printed)
        if found is not None:
            self.kept += 1
            self.fixed += 1
        return found


def objects_in(mask, min_fraction=0.1, min_area=0.002):
    """The separate things in a U^2-Net mask, biggest first; specks and small parts left out."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return []
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [k for k in np.argsort(-areas)
            if areas[k] >= min_fraction * areas.max() and areas[k] >= min_area * mask.size]
    return [(labels == k + 1).astype(np.uint8) for k in keep]


def choose_prompt(images, segmenter, samples=9, log=print, grow=None, rank=1, info=None, sheet=None):
    """The frame whose mask is the safest start for SAM 2, and that mask."""
    n = len(images)
    candidates = np.unique(np.linspace(n * 0.1, n * 0.9, samples).round().astype(int))
    found, counts = [], []
    for i in candidates:
        m = segmenter(images[i])
        parts = objects_in(m)
        counts.append(len(parts))
        if len(parts) > 1 or rank > 1:
            if len(parts) < rank:
                continue                         # the wanted object is not seen apart here
            m = parts[rank - 1]                  # rank 1 is the biggest object, 2 the next
        if grow is not None:
            m = grow(images[i], m)
        if sheet is not None:
            m = sheet(i, m)
            if m is None:
                continue                         # the sheet only, no object found on it here
        blobs = cv2.connectedComponents(m, connectivity=8)[0] - 1
        border = border_share(m)
        found.append((i, m, m.mean(), blobs, border))
    objects = int(np.median(counts)) if counts else 0
    if info is not None:
        info["objects"] = objects
    if sheet is not None and sheet.seen:
        if sheet.empty_sheet():
            raise NoObjectOnSheet(
                f"no object: the marker sheet is seen in {sheet.seen} of {len(candidates)} sampled frames, "
                f"but something stands on it in only {sheet.kept}. Nothing was modelled; put the object "
                f"in the middle of the sheet and film again")
        log(f"marker sheet seen in {sheet.seen} of {len(candidates)} sampled frames: modelling what stands "
            f"on it, not the sheet ({sheet.fixed} mask(s) taken off the sheet)")
    if not found:
        raise RuntimeError(f"object {rank} not found: at most {max(counts, default=0)} objects seen apart")
    if objects > 1 or rank > 1:
        log(f"{objects} objects in view: modelling the {'biggest' if rank == 1 else f'number {rank} by size'}")
    median_area = np.median([a for _, _, a, _, _ in found])
    def score(item):
        _, _, area, blobs, border = item
        # best: one blob, not cut by the edge, and a usual size for this video
        return (blobs != 1) * 10 + border * 5 + abs(area - median_area) / max(median_area, 1e-6)
    best = min(found, key=score)
    log(f"prompt frame {best[0]} (area {best[2]:.2f}, {best[3]} blob(s))")
    return int(best[0]), best[1]


class LearnedSegmenter:
    """U^2-Net through rembg: the most eye-catching thing in the picture, to find the object for SAM 2."""

    def __init__(self):
        import onnxruntime as ort
        from rembg import new_session
        # DirectML runs the network on any Windows GPU; CPU otherwise
        providers = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in ort.get_available_providers()]
        self.session = new_session("u2net", providers=providers + ["CPUExecutionProvider"])
        self.device = (providers + ["CPU"])[0].replace("ExecutionProvider", "")

    def __call__(self, image):
        from rembg import remove
        mask = np.asarray(remove(image, session=self.session, only_mask=True))
        mask = (mask > 127).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def sam2_masks(images, size="small", log=print, rank=1, info=None):
    """Masks for every frame: the object is found, then followed by SAM 2."""
    grow = WholeObject(size)
    prompt_frame, prompt_mask = choose_prompt(images, LearnedSegmenter(), log=log, grow=grow, rank=rank,
                                              info=info, sheet=SheetGuard(images, grow))
    del grow                       # frees the image model before the video model loads
    seg = VideoSegmenter(size)
    log(f"SAM 2 ({MODELS[size]}) on {seg.device}")
    masks = seg(images, prompt_frame, prompt_mask, log=log)
    del seg
    free_gpu()
    return masks
