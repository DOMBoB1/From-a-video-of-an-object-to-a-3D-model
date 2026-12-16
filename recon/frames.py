"""Turn a video (or a folder of images) into a list of sharp frames, and pick the best frames for the guesses."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .maskcheck import border_share
from .postprocess import angle_between

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class Frame:
    index: int          # position in the kept frames: 0, 1, 2 and so on
    name: str           # where it came from, for example "video frame 120"
    image: np.ndarray   # BGR image (OpenCV convention)


def blur_score(image: np.ndarray) -> float:
    """How sharp a frame is: higher is sharper."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    # a blurry picture has few edges, so its Laplacian is nearly flat and the variance is small
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def resize_to_width(image: np.ndarray, max_width: int) -> np.ndarray:
    """Make the image at most max_width wide, keeping its proportions."""
    h, w = image.shape[:2]
    if w <= max_width:
        return image
    scale = max_width / w
    return cv2.resize(image, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _open(video_path, upright):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    # phones save portrait videos sideways with a rotate flag; this applies it
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1 if upright else 0)
    return cap


def frame_count(video_path) -> int:
    """Number of frames in the video; counted by reading if the file does not say."""
    cap = _open(video_path, upright=False)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 0
        while cap.grab():
            total += 1
    cap.release()
    return total


def extract_frames(video_path, step: int = 5, max_frames: int = 80,
                   max_width: int = 1280, upright: bool = True) -> list[Frame]:
    """At most max_frames sharp frames, the sharpest one of each block of frames."""
    if not Path(video_path).is_file():
        raise FileNotFoundError(f"video not found: {video_path}")
    # a longer block for a long video, so the frames still cover the whole circle around the object
    step = max(step, -(-frame_count(video_path) // max_frames))
    cap = _open(video_path, upright)

    frames: list[Frame] = []
    block: list[tuple[float, int, np.ndarray]] = []   # (sharpness, position, image)
    position = 0
    while len(frames) < max_frames:
        ok, image = cap.read()
        if not ok:
            break
        block.append((blur_score(image), position, image))
        position += 1
        if len(block) == step:
            frames.append(_sharpest(block, len(frames), max_width))
            block = []
    if block and len(frames) < max_frames:
        frames.append(_sharpest(block, len(frames), max_width))
    cap.release()
    return frames


def _sharpest(block, index, max_width) -> Frame:
    score, position, image = max(block, key=lambda b: b[0])
    return Frame(index, f"video frame {position}", resize_to_width(image, max_width))


def load_images(folder, max_frames: int = 80, max_width: int = 1280) -> list[Frame]:
    """Frames from a folder of images in name order, at most max_frames spread over the folder."""
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if len(paths) > max_frames:
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, max_frames).round().astype(int)]
    frames = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            continue
        frames.append(Frame(len(frames), path.name, resize_to_width(image, max_width)))
    if not frames:
        raise FileNotFoundError(f"no images found in {folder}")
    return frames


def load_frames(source, step: int = 5, max_frames: int = 80, max_width: int = 1280) -> list[Frame]:
    """Frames from a video file (extract_frames) or a folder of images (load_images)."""
    source = Path(source)
    if source.is_dir():
        return load_images(source, max_frames, max_width)
    return extract_frames(source, step, max_frames, max_width)


def frame_score(mask):
    """How good a frame is for a guess: the object large, central and not cut by the edge."""
    h, w = mask.shape
    if mask.sum() == 0:
        return -1.0
    border = border_share(mask)
    ys, xs = np.nonzero(mask)
    off_centre = np.hypot(xs.mean() / w - 0.5, ys.mean() / h - 0.5)
    return mask.mean() - 2.0 * border - 0.5 * off_centre


def object_sharpness(image, mask):
    """How sharp the object itself is (its outline left out); low means blurred."""
    inner = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    if inner.sum() < 100:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F)[inner].var())


def pick_frames(masks, n, min_gap, images=None, angles=None):
    """The n best frames for the guesses, spread around the object so each guess sees another side."""
    score = {i: frame_score(masks[i]) for i in masks}
    if images is not None:
        sharp = {i: object_sharpness(images[i], masks[i]) for i in masks}
        median = max(np.median(list(sharp.values())), 1e-6)
        for i in masks:
            ratio = max(sharp[i] / median, 1e-3)
            # TripoSG copies motion blur into the shape as fake rings, so blurred frames lose points
            score[i] += 0.25 * np.log2(ratio) - (1.0 if ratio < 0.6 else 0.0)
    ranked = sorted(masks, key=score.get, reverse=True)
    if angles:
        posed = [i for i in ranked if i in angles]
        # three quarters of an even split (90 degrees for 3 views) leaves room to prefer the best frames;
        # a short orbit cannot fit that, so the spacing is halved until it fits
        spacing = 270.0 / n
        while spacing >= 10:
            picks = _spread_best(posed, n, score,
                                 lambda i, j: angle_between(angles[i], angles[j]) >= spacing)
            if picks:
                return picks
            spacing /= 2
    return _spread(ranked, n, lambda i, j: abs(i - j) >= min_gap)


def _spread_best(ranked, n, score, far_enough, starts=10):
    """n items far enough apart with the highest total score, or an empty list."""
    options = []
    # starting only from the best one can block the rest, so each of the best few is tried first
    for first in ranked[:starts]:
        picks = _spread([first] + [i for i in ranked if i != first], n, far_enough)
        if len(picks) == n:
            options.append(picks)
    return max(options, key=lambda p: sum(score[i] for i in p), default=[])


def _spread(ranked, n, far_enough):
    """Up to n items, best first, each far enough from those already taken."""
    picks = []
    for i in ranked:
        if all(far_enough(i, j) for j in picks):
            picks.append(i)
            if len(picks) == n:
                break
    return picks
