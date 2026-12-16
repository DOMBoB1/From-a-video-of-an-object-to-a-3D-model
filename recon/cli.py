"""My SfM from start to end: frames, spots, matches, tracks, cameras, points.

Run as  python -m recon video.mp4 --out outputs/work/name ; it writes cameras.json and points.ply there.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from . import export, postprocess
from .features import detect_features, match_features
from .frames import load_frames
from .geometry import verify_matches
from .sfm import run_sfm
from .tracks import build_tracks


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Reconstruct a 3D point cloud of an object from a video.")
    p.add_argument("input", help="video file, or a folder of images")
    p.add_argument("--out", default="outputs/work", help="output folder (default: outputs/work)")
    p.add_argument("--step", type=int, default=5, help="keep one frame per STEP video frames at least (raised so that "
                   "--max-frames frames cover the whole video)")
    p.add_argument("--max-frames", type=int, default=80)
    p.add_argument("--max-width", type=int, default=1280, help="downscale frames to this width")
    p.add_argument("--focal", type=float, help="focal length in pixels (at --max-width); default guess 0.75*max(w,h)")
    p.add_argument("--features", type=int, default=4000, help="SIFT features per frame")
    p.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio test threshold")
    p.add_argument("--window", type=int, default=3, help="match each frame with the next WINDOW frames")
    p.add_argument("--loop-stride", type=int, default=5,
                   help="also match every pair of keyframes (one in N frames) for loop closure; 0 = off")
    p.add_argument("--fixed-focal", action="store_true",
                   help="do not refine the focal length in the final bundle adjustment")
    p.add_argument("--max-error", type=float, default=4.0, help="max reprojection error in pixels")
    p.add_argument("--min-angle", type=float, default=1.5, help="min triangulation angle in degrees")
    p.add_argument("--min-pnp", type=int, default=15, help="min 2D-3D inliers to accept a camera pose")
    p.add_argument("--no-ba", action="store_true", help="skip bundle adjustment")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.1f}s] {msg}")

    # frames
    frames = load_frames(args.input, args.step, args.max_frames, args.max_width)
    if len(frames) < 2:
        raise SystemExit("need at least 2 frames")
    h, w = frames[0].image.shape[:2]
    log(f"{len(frames)} frames of {w}x{h}")

    # the focal length is guessed from the picture size (a phone sees about 67 degrees along the
    # long side); bundle adjustment corrects it later
    focal = args.focal or 0.75 * max(w, h)
    K = np.array([[focal, 0.0, w / 2.0], [0.0, focal, h / 2.0], [0.0, 0.0, 1.0]])
    log(f"focal length {K[0, 0]:.0f} px")

    # features
    keypoints, descriptors = [], []
    for f in frames:
        pts, desc = detect_features(f.image, args.features)
        keypoints.append(pts)
        descriptors.append(desc)
    log(f"SIFT: {np.mean([len(k) for k in keypoints]):.0f} keypoints per frame on average")

    pair_matches = {}
    # each frame is matched with the next few, plus every pair of keyframes (one in loop_stride);
    # those far pairs join the end of the circle to its start, so bundle adjustment can pull out the drift
    n = len(frames)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, min(i + 1 + args.window, n))]
    if args.loop_stride > 0:
        keyframes = list(range(0, n, args.loop_stride))
        pairs += [(a, b) for ai, a in enumerate(keyframes) for b in keyframes[ai + 1:] if b - a > args.window]
    raw_count = 0
    loop_pairs = 0
    for i, j in pairs:
        m = match_features(descriptors[i], descriptors[j], args.ratio)
        raw_count += len(m)
        m = verify_matches(keypoints[i], keypoints[j], m, K)       # drops matches that break one camera motion
        if len(m) >= 20:
            pair_matches[(i, j)] = m
            loop_pairs += j - i > args.window
    counts = [len(m) for m in pair_matches.values()]
    log(f"matching: {len(pair_matches)} pairs ({loop_pairs} long-range keyframe pairs), "
        f"{np.median(counts) if counts else 0:.0f} verified matches per pair (median), "
        f"{sum(counts)}/{raw_count} matches kept after geometric verification")

    # tracks
    tracks = build_tracks([len(k) for k in keypoints], pair_matches)
    lengths = [len(t) for t in tracks.observations]
    log(f"tracks: {len(tracks)} (mean length {np.mean(lengths):.1f} frames)")

    # incremental SfM with bundle adjustment
    images = [f.image for f in frames]
    rec = run_sfm(K, images, keypoints, pair_matches, tracks, min_angle=args.min_angle,
                  max_error=args.max_error, min_pnp_points=args.min_pnp, use_ba=not args.no_ba,
                  refine_focal=not args.fixed_focal, log=log)
    errors = rec.reprojection_errors(keypoints)
    log(f"result: {len(rec.poses)}/{len(frames)} cameras, {len(rec.points)} points, "
        f"median reprojection error {np.median(errors):.2f} px")
    coverage, gap = postprocess.orbit_coverage(rec.poses)
    log(f"orbit coverage: {coverage:.0f} degrees around the object (largest unseen gap {gap:.0f} degrees)"
        + ("" if coverage >= 330 else "  <- not a full turn: the unseen side will be guessed"))

    # clean up and save
    ids, xyz, rgb = rec.point_arrays()
    xyz, rgb = postprocess.remove_outliers(xyz, rgb)
    log(f"after cleaning: {len(xyz)} points")
    export.write_ply(out / "points.ply", xyz, rgb)
    export.write_cameras_json(out / "cameras.json", rec.poses, K, [f.name for f in frames])
    log(f"saved {out / 'points.ply'} and {out / 'cameras.json'}")


if __name__ == "__main__":
    main()
