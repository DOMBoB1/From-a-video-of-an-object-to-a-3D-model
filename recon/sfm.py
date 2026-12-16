"""My Structure from Motion, one frame at a time: a starting pair, then PnP for each new frame, new points, bundle adjustment."""
import numpy as np

from . import geometry as geo
from .bundle_adjust import bundle_adjust
from .tracks import Tracks


class Reconstruction:
    """What SfM has built so far: cameras, 3D points, their colours and where each point was seen."""

    def __init__(self, K):
        self.K = K
        self.poses: dict[int, tuple[np.ndarray, np.ndarray]] = {}   # each placed frame's R and t
        self.points: dict[int, np.ndarray] = {}                      # each track's 3D point
        self.colors: dict[int, np.ndarray] = {}                      # each track's colour
        self.obs: dict[int, dict[int, int]] = {}                     # each track's spot in every frame that sees it
        self.failed_frames: set[int] = set()

    def point_arrays(self):
        """The points and their colours as arrays."""
        ids = sorted(self.points)
        xyz = np.array([self.points[i] for i in ids]).reshape(-1, 3)
        rgb = np.array([self.colors[i] for i in ids]).reshape(-1, 3)
        return ids, xyz, rgb

    def reprojection_errors(self, keypoints):
        """How far, in pixels, each point lands from where it was seen."""
        errors = []
        for pid, obs in self.obs.items():
            X = self.points[pid][None]
            for frame, kp in obs.items():
                R, t = self.poses[frame]
                errors.append(geo.reprojection_errors(X, keypoints[frame][kp][None], self.K, R, t)[0])
        return np.array(errors)


def pixel_color(image, xy):
    """The colour of the pixel under a spot."""
    h, w = image.shape[:2]
    x = int(np.clip(round(xy[0]), 0, w - 1))
    y = int(np.clip(round(xy[1]), 0, h - 1))
    b, g, r = image[y, x]
    return np.array([r, g, b], np.uint8)


def _good_points(K, R1, t1, R2, t2, pts1, pts2, min_angle, max_error):
    """New 3D points and which ones to keep."""
    X = geo.triangulate(K, R1, t1, R2, t2, pts1, pts2)
    in_front = (geo.depths(X, R1, t1) > 0) & (geo.depths(X, R2, t2) > 0)
    angles = geo.triangulation_angles(X, geo.camera_center(R1, t1), geo.camera_center(R2, t2))
    err1 = geo.reprojection_errors(X, pts1, K, R1, t1)
    err2 = geo.reprojection_errors(X, pts2, K, R2, t2)
    # kept only if in front of both cameras, seen from different enough directions, and landing where seen
    keep = in_front & (angles > min_angle) & (err1 < max_error) & (err2 < max_error)
    return X, keep


def choose_initial_pair(K, keypoints, pair_matches, min_matches, min_angle, max_error):
    """The best pair of frames to start from: the one that gives the most good 3D points."""
    # many matches are not enough: the two frames must also be far enough apart to measure depth
    best = None
    for (i, j), matches in pair_matches.items():
        if len(matches) < min_matches:
            continue
        pts1 = keypoints[i][matches[:, 0]]
        pts2 = keypoints[j][matches[:, 1]]
        pose = geo.estimate_relative_pose(pts1, pts2, K)
        if pose is None:
            continue
        R, t, inliers = pose
        if inliers.sum() < min_matches:
            continue
        X, keep = _good_points(K, np.eye(3), np.zeros(3), R, t, pts1[inliers], pts2[inliers],
                               min_angle, max_error)
        score = int(keep.sum())
        if best is None or score > best[0]:
            best = (score, i, j, R, t, matches[inliers])
    return best


def _add_point(rec, tid, X, color, observations):
    """Store one new 3D point."""
    rec.points[tid] = X
    rec.colors[tid] = color
    rec.obs[tid] = dict(observations)


def _extend_observations(rec, tracks, keypoints, new_ids, max_error):
    """Add the other placed frames that see a new point, if it lands close enough there."""
    for tid in new_ids:
        for frame, kp in tracks.observations[tid].items():
            if frame in rec.poses and frame not in rec.obs[tid]:
                R, t = rec.poses[frame]
                err = geo.reprojection_errors(rec.points[tid][None], keypoints[frame][kp][None], rec.K, R, t)[0]
                if err < max_error:
                    rec.obs[tid][frame] = kp


def _triangulate_new_points(rec, frame, tracks, keypoints, images, min_angle, max_error):
    """New 3D points for the tracks this frame sees that have no point yet."""
    R_new, t_new = rec.poses[frame]
    C_new = geo.camera_center(R_new, t_new)
    by_partner: dict[int, list[tuple[int, int, int]]] = {}       # for each older frame: the tracks it shares with the new one
    for kp, tid in tracks.index[frame].items():
        if tid in rec.points:
            continue
        partner, best_baseline = None, 0.0
        for other, kp_other in tracks.observations[tid].items():
            if other in rec.poses and other != frame:
                baseline = np.linalg.norm(geo.camera_center(*rec.poses[other]) - C_new)
                if baseline > best_baseline:      # the partner farthest away gives the surest depth
                    partner, best_baseline, kp_partner = other, baseline, kp_other
        if partner is not None:
            by_partner.setdefault(partner, []).append((tid, kp, kp_partner))

    new_ids = []
    for partner, items in by_partner.items():
        R_p, t_p = rec.poses[partner]
        tids = [it[0] for it in items]
        pts_new = keypoints[frame][[it[1] for it in items]]
        pts_p = keypoints[partner][[it[2] for it in items]]
        X, keep = _good_points(rec.K, R_new, t_new, R_p, t_p, pts_new, pts_p, min_angle, max_error)
        for k in np.flatnonzero(keep):
            tid = tids[k]
            _add_point(rec, tid, X[k], pixel_color(images[frame], pts_new[k]),
                       {frame: items[k][1], partner: items[k][2]})
            new_ids.append(tid)
    _extend_observations(rec, tracks, keypoints, new_ids, max_error)
    return len(new_ids)


def _next_frame(rec, tracks, num_frames):
    """The next frame to place: the one that sees the most known 3D points."""
    has_point = np.zeros(len(tracks), bool)
    has_point[list(rec.points)] = True
    best_frame, best_count = None, 0
    for f in range(num_frames):
        if f in rec.poses or f in rec.failed_frames:
            continue
        count = int(has_point[tracks.frame_track_ids[f]].sum())
        if count > best_count:
            best_frame, best_count = f, count
    if best_frame is None:
        return None, []
    pairs = [(tid, kp) for kp, tid in tracks.index[best_frame].items() if tid in rec.points]
    return best_frame, pairs


def local_bundle_adjust(rec, keypoints, recent_frames, max_iterations=8):
    """Bundle adjustment of the points the newest frames see."""
    # older cameras that see them take part but stay fixed, so the problem stays small (COLMAP does the same)
    recent = set(recent_frames)
    point_ids = [pid for pid, obs in rec.obs.items() if recent & obs.keys()]
    if len(point_ids) < 10:
        return 0.0, 0.0
    points = {pid: rec.points[pid] for pid in point_ids}
    obs = {pid: rec.obs[pid] for pid in point_ids}
    frames = {f for pid in point_ids for f in obs[pid]}
    poses = {f: rec.poses[f] for f in frames}
    before, after = bundle_adjust(rec.K, poses, points, obs, keypoints, max_iterations=max_iterations,
                                  fixed_frames=frames - recent)
    rec.poses.update(poses)
    rec.points.update(points)
    return before, after


def filter_observations(rec, keypoints, max_error):
    """Remove sightings that land too far or behind a camera, then points seen by fewer than 2 frames."""
    removed_obs, removed_pts = 0, 0
    for tid in list(rec.points):
        X = rec.points[tid][None]
        for frame in list(rec.obs[tid]):
            R, t = rec.poses[frame]
            err = geo.reprojection_errors(X, keypoints[frame][rec.obs[tid][frame]][None], rec.K, R, t)[0]
            if err > max_error or geo.depths(X, R, t)[0] <= 0:
                del rec.obs[tid][frame]
                removed_obs += 1
        if len(rec.obs[tid]) < 2:
            del rec.points[tid], rec.colors[tid], rec.obs[tid]
            removed_pts += 1
    return removed_obs, removed_pts


def run_sfm(K, images, keypoints, pair_matches, tracks: Tracks, *, min_init_matches=100,
            min_angle=1.5, max_error=4.0, min_pnp_points=15, use_ba=True, ba_every=5,
            refine_focal=False, log=print) -> Reconstruction:
    """Place as many frames as possible and build the 3D points."""
    rec = Reconstruction(K)
    n = len(images)

    init = choose_initial_pair(K, keypoints, pair_matches, min_init_matches, min_angle, max_error)
    if init is None:
        raise RuntimeError("no frame pair with enough matches; film slower / more texture")
    score, i, j, R, t, matches = init
    rec.poses[i] = (np.eye(3), np.zeros(3))      # the first camera defines the world
    rec.poses[j] = (R, t)                        # the second from the essential matrix
    pts1, pts2 = keypoints[i][matches[:, 0]], keypoints[j][matches[:, 1]]
    X, keep = _good_points(K, *rec.poses[i], *rec.poses[j], pts1, pts2, min_angle, max_error)
    for k in np.flatnonzero(keep):
        tid = tracks.track_of(i, int(matches[k, 0]))
        if tid is None or tid != tracks.track_of(j, int(matches[k, 1])):
            continue
        _add_point(rec, tid, X[k], pixel_color(images[i], pts1[k]),
                   {i: int(matches[k, 0]), j: int(matches[k, 1])})
    log(f"initial pair: frames {i} and {j}, {len(rec.points)} points")

    since_ba = 0
    recent: list[int] = []                         # registration order, for local bundle adjustment
    while True:
        frame, pairs = _next_frame(rec, tracks, n)       # 3D points it sees and where it sees them
        if frame is None or len(pairs) < min_pnp_points:
            break
        X = np.array([rec.points[tid] for tid, _ in pairs])
        px = keypoints[frame][[kp for _, kp in pairs]]
        result = geo.solve_pnp(X, px, K, max_error)      # where the camera was
        if result is None or len(result[2]) < min_pnp_points:
            rec.failed_frames.add(frame)
            log(f"frame {frame}: PnP failed ({len(pairs)} candidates), skipped")
            continue
        R, t, inliers = result
        rec.poses[frame] = (R, t)
        for k in inliers:
            tid, kp = pairs[k]
            rec.obs[tid][frame] = kp
        added = _triangulate_new_points(rec, frame, tracks, keypoints, images, min_angle, max_error)   # the cloud grows one frame at a time
        log(f"frame {frame}: registered with {len(inliers)} inliers, +{added} points "
            f"({len(rec.poses)}/{n} cameras, {len(rec.points)} points)")

        since_ba += 1
        recent.append(frame)
        if use_ba and since_ba >= ba_every:             # every 5 frames, so small errors do not pile up
            before, after = local_bundle_adjust(rec, keypoints, recent[-2 * ba_every:])
            ro, rp = filter_observations(rec, keypoints, max_error)
            log(f"  local bundle adjustment: rms {before:.2f} -> {after:.2f} px, removed {ro} obs / {rp} points")
            since_ba = 0

    if use_ba and len(rec.poses) >= 2:
        f_before = K[0, 0]
        # at the end everything together, the focal length too
        before, after = bundle_adjust(K, rec.poses, rec.points, rec.obs, keypoints, max_iterations=50,
                                      refine_focal=refine_focal)
        ro, rp = filter_observations(rec, keypoints, max_error)
        log(f"final bundle adjustment: rms {before:.2f} -> {after:.2f} px, removed {ro} obs / {rp} points"
            + (f", focal {f_before:.0f} -> {K[0, 0]:.0f} px" if refine_focal else ""))
        if refine_focal and len(rec.poses) >= 3:         # second pass: poses and points adapt to the new focal
            before, after = bundle_adjust(K, rec.poses, rec.points, rec.obs, keypoints, max_iterations=30,
                                          refine_focal=True)
            filter_observations(rec, keypoints, max_error)
            log(f"refinement pass: rms {before:.2f} -> {after:.2f} px, focal {K[0, 0]:.0f} px")
    return rec
