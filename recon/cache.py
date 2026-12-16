"""Runs my SfM as its own program, gets VGGT, and with --reuse keeps masks and cameras between runs.

Everything saved gets a fingerprint of the video and the frames; a different fingerprint means it is computed again.
"""
import atexit
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .export import load_sfm_poses


def has_key(key_file, key):
    """Was the cache next to key_file saved with this key?"""
    key_file = Path(key_file)
    return key_file.exists() and key_file.read_text() == key


def cache_key(source, frames):
    """A fingerprint of the video and of which frames were taken and their size."""
    source = Path(source)
    files = [source / f.name for f in frames] if source.is_dir() else [source]
    h = hashlib.sha1()
    for path in files:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    h.update("|".join(f.name for f in frames).encode())
    h.update(str(frames[0].image.shape).encode())
    return h.hexdigest()


# the second try: each frame matched with 6 next frames instead of 3, a camera accepted with 10 points
# instead of 15, and the ratio test at 0.8 instead of 0.75
RELAXED_SFM = ["--window", "6", "--min-pnp", "10", "--ratio", "0.8"]

_RUNNING = set()                                 # SfM processes still working


@atexit.register
def _stop_sfm():
    """A run that ends early (no object on the sheet, an error) stops its SfM too."""
    for p in list(_RUNNING):
        p.kill()


def _run_sfm(source, args, out_dir, extra, log):
    """Run my SfM as a separate program and wait for it; True if it wrote cameras.json."""
    # a separate program, so it uses the processor fully while this one drives the graphics card
    cmd = [sys.executable, "-m", "recon", str(source), "--out", str(out_dir), "--step", str(args.step),
           "--max-frames", str(args.max_frames), "--max-width", str(args.max_width)] + extra
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    _RUNNING.add(p)
    try:
        stdout, stderr = p.communicate()
    finally:
        _RUNNING.discard(p)
    for line in stdout.splitlines():
        if "result:" in line or "orbit coverage" in line:
            log("   " + line.split("] ", 1)[-1].split("  <-")[0])
    if p.returncode != 0:                        # show why, not only that it failed
        for line in stderr.strip().splitlines()[-3:]:
            log("   SfM: " + line)
    return p.returncode == 0 and (Path(out_dir) / "cameras.json").exists()


def _same_frame_size(K, image_size):
    """Were these cameras found on frames of this size? The picture's centre tells."""
    w, h = image_size
    return abs(K[0, 2] - w / 2) <= 0.1 * w and abs(K[1, 2] - h / 2) <= 0.1 * h


def get_poses(source, args, sfm_dir, n_frames, log=print, min_fraction=0.7, image_size=None, key=None,
              reuse=False):
    """The cameras from my SfM, saved in sfm_dir, and K."""
    sfm_dir = Path(sfm_dir)
    cams = sfm_dir / "cameras.json"
    key_file = sfm_dir / "cache_key.txt"
    if not reuse:
        shutil.rmtree(sfm_dir, ignore_errors=True)
    if cams.exists() and key is not None and not has_key(key_file, key):
        log("saved camera poses are for another video or other frame settings; computing them again")
        shutil.rmtree(sfm_dir, ignore_errors=True)
    if cams.exists() and image_size is not None and not _same_frame_size(load_sfm_poses(cams)[1], image_size):
        log("saved camera poses are for frames of another size or orientation; computing them again")
        shutil.rmtree(sfm_dir, ignore_errors=True)
    if not cams.exists():
        log(f"computing camera poses (SfM, CPU) into {sfm_dir} ...")
        if not _run_sfm(source, args, sfm_dir, [], log):
            log("   SfM failed")
    tried = sfm_dir / "relaxed_tried.txt"
    count = len(load_sfm_poses(cams)[0]) if cams.exists() else 0
    # a plain or shiny object gives few spots, so if under 70 % of the frames are placed
    # SfM runs once more with relaxed matching, and the result that places more is kept
    if count < min_fraction * n_frames and not tried.exists():
        log(f"only {count} of {n_frames} frames placed; trying again with relaxed matching ...")
        alt = sfm_dir.with_name(sfm_dir.name + "_relaxed")
        if _run_sfm(source, args, alt, RELAXED_SFM, log):
            alt_count = len(load_sfm_poses(alt / "cameras.json")[0])
            if alt_count > count:
                sfm_dir.mkdir(parents=True, exist_ok=True)
                for f in ("cameras.json", "points.ply"):
                    if (alt / f).exists():
                        shutil.copy2(alt / f, sfm_dir / f)
                log(f"   relaxed matching placed {alt_count} frames instead of {count}: using it")
            else:
                log(f"   relaxed matching placed {alt_count} frames: keeping the first result")
        shutil.rmtree(alt, ignore_errors=True)
        sfm_dir.mkdir(parents=True, exist_ok=True)
        tried.write_text("relaxed SfM already tried for this video")
    if key is not None and sfm_dir.exists():
        key_file.write_text(key)
    if not cams.exists():
        log("   continuing without camera poses")
        return None, None
    poses, K = load_sfm_poses(cams)
    return {f: p for f, p in poses.items() if f < n_frames}, K


def get_witness(images, vggt_dir, key, reuse, log=print):
    """VGGT's cameras and points for the jury, or None if VGGT is missing or fails."""
    from . import vggt
    from .export import read_ply, write_cameras_json, write_ply
    if not vggt.available():
        log("VGGT not set up (third_party/vggt); the jury has no witness, using SfM alone")
        return None
    vggt_dir = Path(vggt_dir)
    cams, pts, key_file = vggt_dir / "cameras.json", vggt_dir / "points.ply", vggt_dir / "cache_key.txt"
    if reuse and cams.exists() and pts.exists() and has_key(key_file, key):
        poses, K = load_sfm_poses(cams)
        points, colors = read_ply(pts)
        log(f"VGGT poses from {vggt_dir}")
        return poses, K, points, colors
    log("VGGT: finding the camera poses another way (GPU, about 30 s) ...")
    try:
        poses, K, points, colors = vggt.estimate(images, log=log)
    except Exception as e:                     # out of memory, missing weights, ...
        log(f"   VGGT failed ({type(e).__name__}: {e}); using SfM alone")
        return None
    vggt_dir.mkdir(parents=True, exist_ok=True)
    write_cameras_json(cams, poses, K, [str(i) for i in range(len(images))])
    write_ply(pts, points, colors)
    key_file.write_text(key)
    return poses, K, points, colors


def load_masks(path, key_file, key, shape, log=print):
    """The saved masks, or None if they belong to another video or another frame size."""
    if not has_key(key_file, key):
        log(f"saved masks in {path} are for another video or other frame settings; recomputing")
        return None
    saved = np.load(path)
    masks = {int(k): saved[k] for k in saved.files}
    if any(m.shape != tuple(shape) for m in masks.values()):
        log(f"saved masks in {path} are for frames of another size or orientation; recomputing")
        return None
    log(f"masks from {path}")
    return masks


def save_masks(path, key_file, masks, key):
    """Save the masks with the video's fingerprint."""
    np.savez_compressed(path, **{str(k): m for k, m in masks.items()})
    Path(key_file).write_text(key)
