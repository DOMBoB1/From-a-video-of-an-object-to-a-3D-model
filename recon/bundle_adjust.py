"""Bundle adjustment: move all cameras and points together so every point lands where it was seen."""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def _collect(poses, points, obs, keypoints):
    """Every sighting as a camera number, a point number and the pixel where it was seen."""
    frames = sorted(poses)
    frame_pos = {f: i for i, f in enumerate(frames)}
    point_ids = sorted(points)
    point_pos = {p: i for i, p in enumerate(point_ids)}
    cam_idx, pt_idx, pixels = [], [], []
    for pid in point_ids:
        for frame, kp in obs[pid].items():
            if frame in frame_pos:
                cam_idx.append(frame_pos[frame])
                pt_idx.append(point_pos[pid])
                pixels.append(keypoints[frame][kp])
    return frames, point_ids, np.array(cam_idx), np.array(pt_idx), np.array(pixels, float)


def _project(K, rotvecs, tvecs, X, cam_idx, pt_idx):
    """Where each sighted point lands in its camera, in pixels."""
    cam = Rotation.from_rotvec(rotvecs[cam_idx]).apply(X[pt_idx]) + tvecs[cam_idx]
    z = np.where(np.abs(cam[:, 2]) < 1e-9, 1e-9, cam[:, 2])
    u = K[0, 0] * cam[:, 0] / z + K[0, 2]
    v = K[1, 1] * cam[:, 1] / z + K[1, 2]
    return np.column_stack([u, v])


FOCAL_RANGE = (0.6, 1.2)          # the focal length may move only this far, as a share of the picture's long side


def bundle_adjust(K, poses, points, obs, keypoints, max_iterations: int = 50,
                  loss: str = "soft_l1", f_scale: float = 2.0, fixed_frames=None, refine_focal=False):
    """Improve the cameras and points in place; gives the average error in pixels before and after."""
    frames, point_ids, cam_idx, pt_idx, pixels = _collect(poses, points, obs, keypoints)
    n_cams, n_pts, n_obs = len(frames), len(point_ids), len(cam_idx)
    if n_cams < 2 or n_obs < 10:
        return 0.0, 0.0

    rotvecs = np.array([Rotation.from_matrix(poses[f][0]).as_rotvec() for f in frames])
    tvecs = np.array([poses[f][1] for f in frames], float)
    X = np.array([points[p] for p in point_ids], float)

    fixed = np.zeros(n_cams, bool)
    fixed[0] = True                                 # without a fixed camera the whole scene could slide away
    if fixed_frames:
        fixed |= np.array([f in fixed_frames for f in frames])
    free = np.flatnonzero(~fixed)                   # the cameras allowed to move
    free_slot = np.full(n_cams, -1)                 # each camera's place among the free ones
    free_slot[free] = np.arange(len(free))
    n_cam_params = 6 * len(free)

    # everything that may move, in one list: 6 numbers per free camera, 3 per point, then the focal length
    n_pt_params = 3 * n_pts
    K0 = np.array(K, float)

    def unpack(params):
        """The list of numbers back into cameras, points and K."""
        cams = params[:n_cam_params].reshape(-1, 6)
        rv, tv = rotvecs.copy(), tvecs.copy()
        rv[free] = cams[:, :3]
        tv[free] = cams[:, 3:]
        pts = params[n_cam_params:n_cam_params + n_pt_params].reshape(-1, 3)
        Kc = K0.copy()
        if refine_focal:
            Kc[0, 0] = Kc[1, 1] = params[-1]
        return rv, tv, pts, Kc

    def residuals(params):
        """How far every point lands from where it was seen; this is what gets small."""
        rv, tv, pts, Kc = unpack(params)
        return (_project(Kc, rv, tv, pts, cam_idx, pt_idx) - pixels).ravel()

    x0 = np.concatenate([np.hstack([rotvecs[free], tvecs[free]]).ravel(), X.ravel()]
                        + ([np.array([K0[0, 0]])] if refine_focal else []))

    # each error depends only on its own camera and its own point (and the focal length); telling SciPy
    # this makes the Jacobian almost empty and the solving fast
    pattern = lil_matrix((2 * n_obs, len(x0)), dtype=int)
    rows = np.arange(n_obs)
    slot = free_slot[cam_idx]
    movable = slot >= 0
    for c in range(6):
        pattern[2 * rows[movable], 6 * slot[movable] + c] = 1
        pattern[2 * rows[movable] + 1, 6 * slot[movable] + c] = 1
    for c in range(3):
        pattern[2 * rows, n_cam_params + 3 * pt_idx + c] = 1
        pattern[2 * rows + 1, n_cam_params + 3 * pt_idx + c] = 1
    if refine_focal:
        pattern[:, -1] = 1

    rms_before = float(np.sqrt(np.mean(residuals(x0) ** 2)))
    bounds = (-np.inf, np.inf)
    if refine_focal:
        # a phone's guessed focal length is up to 15 % off, which bends the scene, so it is solved too;
        # it is kept in range because from a short arc focal and depth can trade off and run away
        side = 2.0 * max(K0[0, 2], K0[1, 2])                    # the picture's centre is at half its size
        lo, hi = FOCAL_RANGE[0] * side, FOCAL_RANGE[1] * side
        x0[-1] = np.clip(x0[-1], lo * 1.0001, hi * 0.9999)
        bounds = (np.r_[np.full(len(x0) - 1, -np.inf), lo], np.r_[np.full(len(x0) - 1, np.inf), hi])
    # soft L1 counts big errors less, so a few wrong matches cannot pull everything
    result = least_squares(residuals, x0, jac_sparsity=pattern, method="trf", x_scale="jac", bounds=bounds,
                           loss=loss, f_scale=f_scale, max_nfev=max_iterations, ftol=1e-5, verbose=0)
    rms_after = float(np.sqrt(np.mean(result.fun ** 2)))

    rv, tv, pts, Kc = unpack(result.x)
    for i in free:
        poses[frames[i]] = (Rotation.from_rotvec(rv[i]).as_matrix(), tv[i].copy())
    for i, p in enumerate(point_ids):
        points[p] = pts[i].copy()
    if refine_focal:
        K[0, 0] = K[1, 1] = Kc[0, 0]                 # update the caller's K in place
    return rms_before, rms_after
