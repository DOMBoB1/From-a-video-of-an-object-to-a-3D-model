"""A whole shape, back included, guessed from one frame by TripoSG (VAST, MIT licence).

It is a guess, not a measurement; fit.py then measures it against the video.
Setup once: git clone https://github.com/VAST-AI-Research/TripoSG third_party/TripoSG
"""
import functools
import sys
import types
from pathlib import Path

import cv2
import numpy as np

from .meshclean import largest_piece

ROOT = Path(__file__).resolve().parent.parent
TRIPOSG_DIR = ROOT / "third_party" / "TripoSG"


DECODE_BATCH = 16000      # surface points per batch when TripoSG reads the shape out

STEPS = 30                # diffusion steps
GRID_DEPTH = (7, 8)       # a coarse 128 grid, refined to 256 only near the surface
SEED = 42


def load_pipeline(device="cuda"):
    """TripoSG ready on the graphics card."""
    import torch
    # diso needs a compiler Windows does not have, and only its fast decoder uses it, which is never called here
    if "diso" not in sys.modules:
        stub = types.ModuleType("diso")
        stub.DiffDMC = None
        sys.modules["diso"] = stub
    if not TRIPOSG_DIR.exists():
        raise SystemExit(f"TripoSG code not found in {TRIPOSG_DIR}; see the setup lines at the top of this file")
    sys.path.insert(0, str(TRIPOSG_DIR))
    from huggingface_hub import snapshot_download
    # recent diffusers only loads components whose modules are already imported
    import triposg.models.autoencoders.autoencoder_kl_triposg  # noqa: F401
    import triposg.models.transformers.triposg_transformer  # noqa: F401
    import triposg.schedulers.scheduling_rectified_flow  # noqa: F401
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline
    weights = snapshot_download("VAST-AI/TripoSG")
    # everything in 16 bit, still in normal memory, so it takes half the space on the card
    pipe = TripoSGPipeline.from_pretrained(weights).to(torch.float16)
    # TripoSG's own 50 000 points per batch runs out of memory on 8 GB for shapes with much surface (a mug handle)
    pipe.vae._decode = functools.partial(pipe.vae._decode, num_chunks=DECODE_BATCH)
    return pipe.to(device)


def object_image(image_bgr, mask, padding=0.1):
    """The object on white, cropped and made square, the way TripoSG wants it."""
    from PIL import Image
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    a = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0)[..., None]   # soft edge
    rgb = rgb * a + (1 - a)
    crop = rgb[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    side = int(max(h, w) * (1 + 2 * padding))
    canvas = np.ones((side, side, 3), np.float32)
    oy, ox = (side - h) // 2, (side - w) // 2
    canvas[oy:oy + h, ox:ox + w] = crop
    return Image.fromarray((canvas * 255).astype(np.uint8))


def generate(pipe, image, guidance=7.0):
    """The guessed mesh, its biggest piece only."""
    import torch
    import trimesh
    with torch.no_grad():
        # a fixed seed, so the same frame always gives the same guess
        out = pipe(image=image, generator=torch.Generator().manual_seed(SEED),
                   num_inference_steps=STEPS, guidance_scale=guidance,
                   use_flash_decoder=False, dense_octree_depth=GRID_DEPTH[0],
                   hierarchical_octree_depth=GRID_DEPTH[1]).samples[0]
    if out[0] is None:
        raise RuntimeError("TripoSG found no surface (try another frame)")
    return largest_piece(trimesh.Trimesh(out[0].astype(np.float32), np.ascontiguousarray(out[1])))
