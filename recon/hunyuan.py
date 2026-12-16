"""A 4th guess from up to four sides at once (front, left, back, right): Hunyuan3D-2mv (Tencent).

It is fitted and judged like TripoSG's guesses and used only if it fits better. About 100 s and 6 GB.
Setup once: git clone --depth 1 https://github.com/Tencent/Hunyuan3D-2 third_party/Hunyuan3D-2 and the
tencent/Hunyuan3D-2mv weights into third_party/hy3dgen_models. Its licence does not apply in the EU, the UK or South Korea.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from .geometry import camera_center, plane_axes
from .meshclean import largest_piece
from .gpu import free_gpu

ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = ROOT / "third_party" / "Hunyuan3D-2"
MODELS_DIR = ROOT / "third_party" / "hy3dgen_models"
WEIGHTS = MODELS_DIR / "tencent" / "Hunyuan3D-2mv" / "hunyuan3d-dit-v2-mv" / "model.fp16.safetensors"
VIEWS = {"front": 0, "left": 90, "back": 180, "right": 270}   # Hunyuan's view names and how far the camera turned
MAX_MISS = 30            # a view with no frame within 30 degrees is left out
STEPS = 30               # diffusion steps
NORMAL_STEP_S = 2.4      # seconds per step on the 8 GB laptop GPU (2 Dec 2026)
SLOW_STEP_S = 10.0       # this slow means the card's memory spilled into normal memory (5 to 10 times slower);
                         # a card busy with another program is only about 1.6 times slower
HUNYUAN_NEED_GB = 6.3     # free memory needed just before, else it is skipped: it needs 6.0 GB plus a margin
WATCH_STEPS = 3          # judged on the average of the last few steps


class TooSlow(RuntimeError):
    """Hunyuan3D-2mv stopped because its steps crawl (see StepWatch)."""


class StepWatch:
    """Stops Hunyuan3D-2mv when its steps crawl, so a full card costs the 4th guess and not 20 minutes."""

    def __init__(self, slow_s=SLOW_STEP_S, n=WATCH_STEPS, clock=time.perf_counter, sync=None):
        self.slow_s, self.n, self.clock, self.sync = slow_s, n, clock, sync
        self.times = []

    def __call__(self, step, *_):
        """Called after every step; timing starts at the first, so the warm up is not counted."""
        if self.sync is not None:
            self.sync()                          # GPU work runs ahead of Python: wait for this step
        self.times.append(self.clock())
        if len(self.times) > self.n:
            each = (self.times[-1] - self.times[-1 - self.n]) / self.n
            if each > self.slow_s:
                raise TooSlow(f"its steps took {each:.0f} s each instead of about {NORMAL_STEP_S:.1f} s "
                              f"(all {STEPS}: about {each * STEPS / 60:.0f} min); GPU memory is full")


def available():
    """Are Hunyuan's code and weights there?"""
    return CODE_DIR.exists() and WEIGHTS.exists()


def choose_views(poses, front, up, centre):
    """The frame for each view the video has: front, then the camera turned 90, 180, 270 degrees."""
    e1, e2 = plane_axes(up)
    az = {}
    for f, (R, t) in poses.items():
        c = camera_center(R, t) - centre
        az[f] = np.degrees(np.arctan2(c @ e2, c @ e1)) % 360        # counter clockwise seen from above
    if front not in az:
        front = min(az, key=lambda f: abs(f - front))
    views = {}
    for name, turn in VIEWS.items():
        target = (az[front] + turn) % 360
        f = min(az, key=lambda g: min(abs(az[g] - target), 360 - abs(az[g] - target)))
        if min(abs(az[f] - target), 360 - abs(az[f] - target)) <= MAX_MISS and f not in views.values():
            views[name] = f
    return views


def _rename_dinov2_keys():
    """Rename the weights' old DINOv2 layer names to the ones newer transformers uses, while loading."""
    from hy3dgen.shapegen.models import conditioner
    if getattr(conditioner.SingleImageEncoder, "_renamed", False):
        return
    load = conditioner.SingleImageEncoder.load_state_dict

    def load_renamed(self, sd, *a, **k):
        new = {}
        for key, v in sd.items():
            key = (key.replace("attention.attention.query", "attention.q_proj")
                      .replace("attention.attention.key", "attention.k_proj")
                      .replace("attention.attention.value", "attention.v_proj")
                      .replace("attention.output.dense", "attention.o_proj")
                      .replace("mlp.weights_out", "mlp.down_proj"))
            if "mlp.weights_in" in key:                  # SwiGLU: first half gate, second half up
                gate, up_ = v.chunk(2, dim=0)
                new[key.replace("weights_in", "gate_proj")] = gate
                new[key.replace("weights_in", "up_proj")] = up_
            else:
                new[key] = v
        return load(self, new, *a, **k)
    conditioner.SingleImageEncoder.load_state_dict = load_renamed
    conditioner.SingleImageEncoder._renamed = True


def generate(images_bgr, masks, views, seed=42):
    """The guessed mesh from the chosen frames, its biggest piece only."""
    import torch
    import trimesh
    from PIL import Image
    os.environ.setdefault("HY3DGEN_MODELS", str(MODELS_DIR))
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    _rename_dinov2_keys()
    inputs = {}
    for view, f in views.items():
        rgb = images_bgr[f][:, :, ::-1]
        # the mask goes in as transparency, so Hunyuan sees only the object
        inputs[view] = Image.fromarray(np.dstack([rgb, masks[f].astype(np.uint8) * 255]), "RGBA")
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mv", subfolder="hunyuan3d-dit-v2-mv", variant="fp16", use_safetensors=True)
    watch = StepWatch(sync=torch.cuda.synchronize if torch.cuda.is_available() else None)
    try:
        with torch.no_grad():
            mesh = pipe(image=inputs, num_inference_steps=STEPS, octree_resolution=256, num_chunks=20000,
                        generator=torch.manual_seed(seed), output_type="trimesh",
                        callback=watch, callback_steps=1)[0]
    finally:
        del pipe
        free_gpu()
    return largest_piece(trimesh.Trimesh(mesh.vertices, mesh.faces))
