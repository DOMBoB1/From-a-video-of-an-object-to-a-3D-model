"""The second camera finder for the jury: VGGT (Meta, 2025), all frames in one network pass.

It needs no matched spots, so it still works on plain or shiny objects. Setup once:
git clone https://github.com/facebookresearch/vggt third_party/vggt
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from .gpu import free_gpu

ROOT = Path(__file__).resolve().parent.parent
VGGT_DIR = ROOT / "third_party" / "vggt"
SIZE = 518              # VGGT's input size
MAX_FRAMES = 32         # what fits in 8 GB (about 25 s and 5.7 GB); 48 do not


def available():
    """Is VGGT's code in third_party/vggt?"""
    return VGGT_DIR.exists()


def _prep(img_bgr):
    """The frame the way VGGT wants it: long side 518, sides divisible by 14, centred on white."""
    h, w = img_bgr.shape[:2]
    s = SIZE / max(h, w)
    nw, nh = round(w * s / 14) * 14, round(h * s / 14) * 14
    rgb = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.ones((SIZE, SIZE, 3), np.float32)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = rgb / 255.0
    return canvas, (nw / w, ox, oy, nw, nh)


def _load_model():
    """VGGT on the graphics card, made small enough for 8 GB."""
    import torch
    from vggt.models.vggt import VGGT
    model = VGGT.from_pretrained("facebook/VGGT-1B").eval()
    model.point_head = model.track_head = None        # depth + cameras give the points
    model.aggregator.to(torch.bfloat16)               # the 1 B backbone in 16 bit: 2.4 GB, not 4.7
    model.cuda()
    forward = model.aggregator.forward

    def float_tokens(*a, **k):                        # the heads run in 32 bit
        tokens, start = forward(*a, **k)
        return [None if t is None else t.float() for t in tokens], start
    model.aggregator.forward = float_tokens
    return model


def estimate(images, n_frames=MAX_FRAMES, log=print):
    """Cameras for up to 32 evenly spread frames, K, and coloured points from their depth."""
    import torch
    if str(VGGT_DIR) not in sys.path:
        sys.path.insert(0, str(VGGT_DIR))
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    idx = np.unique(np.linspace(0, len(images) - 1, min(n_frames, len(images))).round().astype(int))
    preps = [_prep(images[i]) for i in idx]
    batch = torch.from_numpy(np.stack([p[0] for p in preps])).permute(0, 3, 1, 2).cuda()
    model = _load_model()
    try:
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens, start = model.aggregator(batch[None].to(torch.bfloat16))
            pose_enc = model.camera_head(tokens)[-1]          # every camera at once, from all frames together
            depth, conf = model.depth_head(tokens, images=batch[None], patch_start_idx=start,
                                           frames_chunk_size=1)       # one frame at a time, to fit in memory
        extr, intr = pose_encoding_to_extri_intri(pose_enc, batch.shape[-2:])
        extr, intr = extr[0].float().cpu().numpy(), intr[0].float().cpu().numpy()
        depth, conf = depth[0, ..., 0].float().cpu().numpy(), conf[0].float().cpu().numpy()
    finally:
        del model
        free_gpu()

    h, w = images[0].shape[:2]
    scale, ox, oy, nw, nh = preps[0][1]
    f = float(np.median(intr[:, 0, 0] / scale))          # one focal length for all, back at the frames' size
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    poses = {int(i): (extr[k][:, :3].astype(float), extr[k][:, 3].astype(float)) for k, i in enumerate(idx)}

    # points from the most confident half of the depth, inside the real picture and not the white border
    world = unproject_depth_map_to_point_map(depth[..., None], extr, intr)
    valid = np.zeros(conf.shape, bool)
    valid[:, oy:oy + nh, ox:ox + nw] = True
    keep = valid & (conf > np.percentile(conf[valid], 50))
    pts = world[keep]
    cols = (np.stack([p[0] for p in preps])[keep] * 255).astype(np.uint8)
    if len(pts) > 80000:
        sel = np.random.default_rng(0).choice(len(pts), 80000, replace=False)
        pts, cols = pts[sel], cols[sel]
    log(f"VGGT: {len(poses)} frames posed in one pass, focal {f:.0f} px")
    return poses, K, pts.astype(np.float32), cols
