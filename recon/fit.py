"""Fit the network's guess to the video: turn, size, place, stretch and widen it until its outline matches every frame.

The network guessed the shape from one picture; the cameras and masks of many frames measure it.
"""
import numpy as np
import cv2
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .geometry import camera_center, closest_point_to_lines
from .maskcheck import describe, posed_frames


class SilhouetteSet:
    """The masks and cameras of the frames, made small (200 pixels wide) so drawing outlines is fast."""

    def __init__(self, poses, K, masks, width=200, max_frames=24):
        frames = posed_frames(poses, masks, max_frames)
        h, w = next(iter(masks.values())).shape
        self.scale = width / w
        self.size = (width, int(round(h * self.scale)))
        self.K = K.copy()
        self.K[:2] *= self.scale
        self.frames = frames
        self.R = np.array([poses[f][0] for f in frames])
        self.t = np.array([poses[f][1] for f in frames])
        self.masks = np.array([cv2.resize(masks[f].astype(np.uint8), self.size,
                                          interpolation=cv2.INTER_AREA) > 0 for f in frames])
        self._prepare_edges()

    def _prepare_edges(self, max_points=300):
        """For each mask: how far every pixel is from its outline, and up to 300 points on it."""
        self.edge_dt, self.edge_pts, self.norm = [], [], []
        rng = np.random.default_rng(0)
        for m in self.masks:
            e = edge_of(m)
            self.edge_dt.append(cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 3))
            pts = np.argwhere(e)
            if len(pts) > max_points:
                pts = pts[rng.choice(len(pts), max_points, replace=False)]
            self.edge_pts.append(pts)
            self.norm.append(max(np.sqrt(m.sum()), 1.0))

    def subset(self, n):
        """The same, with only n frames spread evenly (for the fast early rounds)."""
        out = object.__new__(SilhouetteSet)
        idx = np.linspace(0, len(self.frames) - 1, min(n, len(self.frames))).round().astype(int)
        out.scale, out.size, out.K = self.scale, self.size, self.K
        out.frames = [self.frames[i] for i in idx]
        out.R, out.t, out.masks = self.R[idx], self.t[idx], self.masks[idx]
        out.edge_dt = [self.edge_dt[i] for i in idx]
        out.edge_pts = [self.edge_pts[i] for i in idx]
        out.norm = [self.norm[i] for i in idx]
        return out

    def render(self, X, faces, i, cull=False):
        """The mesh's outline in frame i, drawn on the processor; cull draws only the side facing the camera."""
        cam = X @ self.R[i].T + self.t[i]
        z = cam[:, 2]
        img = np.zeros(self.size[::-1], np.uint8)
        if (z <= 1e-6).any():
            return img.astype(bool)          # mesh behind or around the camera: no valid outline
        if cull:
            a, b, c = cam[faces[:, 0]], cam[faces[:, 1]], cam[faces[:, 2]]
            n = np.cross(b - a, c - a)
            faces = faces[np.einsum("ij,ij->i", n, a) < 0]   # normal points towards the camera
        uv = (cam[:, :2] / z[:, None]) * [self.K[0, 0], self.K[1, 1]] + self.K[:2, 2]
        tris = np.round(uv[faces] * 4).astype(np.int32)     # a quarter pixel precision
        # one call per triangle: drawing them all at once would make the front and back cancel out
        for tri in tris:
            cv2.fillConvexPoly(img, tri, 1, cv2.LINE_8, 2)
        return img.astype(bool)

    def chamfer(self, X, faces, max_points=300, cull=False):
        """How far the mesh's outline is from the mask's, both ways, per frame, relative to the object's size."""
        # unlike the overlap, this changes smoothly as the mesh moves, even before the outlines touch
        out = np.empty(len(self.frames))
        for i in range(len(self.frames)):
            r = self.render(X, faces, i, cull)
            e = edge_of(r)
            pts = np.argwhere(e)
            if len(pts) == 0:
                out[i] = 1.0
                continue
            if len(pts) > max_points:
                pts = pts[:: len(pts) // max_points + 1]
            to_mask = self.edge_dt[i][pts[:, 0], pts[:, 1]].mean()
            dt_r = cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 3)
            mp = self.edge_pts[i]
            to_render = dt_r[mp[:, 0], mp[:, 1]].mean()
            out[i] = min(1.0, 0.5 * (to_mask + to_render) / self.norm[i])
        return out

    def ious(self, X, faces, cull=False):
        """The outline match per frame: overlap divided by union (IoU)."""
        out = np.empty(len(self.frames))
        for i in range(len(self.frames)):
            r = self.render(X, faces, i, cull)
            m = self.masks[i]
            union = np.logical_or(r, m).sum()
            out[i] = np.logical_and(r, m).sum() / union if union else 0.0
        return out


def reduced(mesh, faces):
    """The mesh, or a copy with about this many triangles if it has more."""
    return mesh if len(mesh.faces) <= faces else mesh.simplify_quadric_decimation(face_count=faces)


def edge_of(mask):
    """The outline pixels of a mask."""
    m = mask.astype(np.uint8)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)


def silhouette_centre(sil):
    """Where the object is: the point closest to the rays through every mask's middle."""
    Kinv = np.linalg.inv(sil.K)
    rays = []
    for i in range(len(sil.frames)):
        ys, xs = np.nonzero(sil.masks[i])
        d = sil.R[i].T @ (Kinv @ np.array([xs.mean(), ys.mean(), 1.0]))
        rays.append(d / np.linalg.norm(d))
    return closest_point_to_lines([camera_center(R, t) for R, t in zip(sil.R, sil.t)], rays)


def silhouette_size(sil, centre):
    """The object's rough size: its size in pixels times its distance over the focal length."""
    sizes = []
    for i in range(len(sil.frames)):
        z = (sil.R[i] @ centre + sil.t[i])[2]
        ys, xs = np.nonzero(sil.masks[i])
        if z > 0 and len(xs):
            extent = max(np.ptp(xs), np.ptp(ys))
            sizes.append(extent * z / sil.K[0, 0])
    if not sizes:
        raise ValueError("the object's estimated centre is behind every camera; camera poses or masks are wrong")
    return float(np.median(sizes))


def band_widths(V, log_scales, axis=(0.0, 1.0, 0.0)):
    """Widen or narrow the mesh band by band along its height, blended between bands."""
    # a whole slice is scaled together, so small details like a rim move with it and are never smoothed
    a = np.asarray(axis, float)
    h = V @ a
    t = (h - h.min()) / max(np.ptp(h), 1e-12)
    centres = (np.arange(len(log_scales)) + 0.5) / len(log_scales)
    k = np.exp(np.interp(t, centres, log_scales))
    along = np.outer(h, a)
    centre = (V - along).mean(axis=0)                     # the central axis of the slices
    return along + centre + (V - along - centre) * k[:, None]


def object_axis(V, mesh_up=(0.0, 1.0, 0.0)):
    """The object's own long axis in the mesh, the one of its main axes closest to up."""
    # the network copies the tilt in the picture, so a tilted can's axis is not the mesh's y
    _, vecs = np.linalg.eigh(np.cov((V - V.mean(axis=0)).T))
    up = np.asarray(mesh_up, float)
    a = vecs[:, int(np.argmax(np.abs(vecs.T @ up)))]
    return a if a @ up > 0 else -a


def _transform(params, V, centre, size, band_axis=(0.0, 1.0, 0.0)):
    """Place the mesh with the numbers being fitted: turn, size, shift, then stretch and band widths."""
    # params: 3 for the turn, 1 for the size, 3 for the shift, then 3 stretches, then one width per band
    rot = Rotation.from_rotvec(params[:3]).as_matrix()
    s = np.exp(params[3]) * size
    stretch = np.exp(params[7:10]) if len(params) >= 10 else np.ones(3)
    if len(params) > 10:
        V = band_widths(V, params[10:], band_axis)
    return ((V * stretch) @ rot.T) * s + centre + params[4:7] * size


def candidate_rotations(n_axes=60, n_spins=8):
    """Turns spread evenly: up directions spread over a sphere, each spun 8 ways."""
    k = np.arange(n_axes) + 0.5
    phi = np.arccos(1 - 2 * k / n_axes)
    theta = np.pi * (1 + 5 ** 0.5) * k
    axes = np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])
    out = []
    for a in axes:
        to_axis = Rotation.align_vectors([a], [[0, 0, 1]])[0]
        for spin in np.linspace(0, 2 * np.pi, n_spins, endpoint=False):
            out.append((to_axis * Rotation.from_rotvec([0, 0, spin])).as_rotvec())
    return np.array(out)


AGREES = 0.3        # a frame whose outline match is at least this agrees with the fit
TRIM = 0.2          # the worst 20 % of frames do not count in the fit, in case a camera is wrong
REFINE_MARGIN = 0.1  # a corrected frame's outline match may be this much below the typical one


def fit_mesh(mesh, poses, K, masks, fit_faces=800, quick=False, up=None, bands=6,
             mesh_up=(0.0, 1.0, 0.0), max_tilt_deg=60, score_faces=6000, log=print):
    """The fitted mesh and what the fit found; quick stops after the turn search, enough to rank guesses."""
    fit = _Placement(mesh, poses, K, masks, fit_faces, mesh_up)
    refined = _search(fit, up, mesh_up, max_tilt_deg, quick, log)
    if quick:                                  # about a third of the time
        return None, _quick_info(fit, refined[0][1])
    p = _polish(fit, refined, bands, log)
    return _apply_and_score(fit, mesh, p, poses, K, masks, score_faces, mesh_up, log)


class _Placement:
    """A small copy of the guess (800 triangles) and how the fitted numbers place it in the video."""

    def __init__(self, mesh, poses, K, masks, fit_faces, mesh_up):
        import trimesh
        self.sil = SilhouetteSet(poses, K, masks)
        if len(self.sil.frames) < 3:
            raise ValueError(f"only {len(self.sil.frames)} frames with both a camera pose and a mask; need 3+")
        small = reduced(mesh, fit_faces)
        self.c0 = mesh.bounding_box.centroid
        self.d0 = np.linalg.norm(mesh.extents)
        small = trimesh.Trimesh(np.asarray(small.vertices), np.asarray(small.faces))
        small.fix_normals()                      # consistent, outward-facing triangles where possible
        self.V = (np.asarray(small.vertices) - self.c0) / self.d0
        self.F = np.asarray(small.faces)
        self.centre = silhouette_centre(self.sil)
        self.size = silhouette_size(self.sil, self.centre)
        self.band_axis = object_axis(self.V, mesh_up)
        # drawing only the side facing the camera halves the work, but only if it gives the same outline
        X0 = self.place(np.zeros(7))
        check = self.sil.subset(4)
        self.cull = False
        for faces in (self.F, self.F[:, ::-1]):  # try both orientations of the triangles
            agree = [np.logical_and(a, b).sum() / max(np.logical_or(a, b).sum(), 1)
                     for a, b in ((check.render(X0, faces, i), check.render(X0, faces, i, True))
                                  for i in range(len(check.frames)))]
            if min(agree) > 0.995:
                self.F, self.cull = faces, True
                break

    def place(self, p, verts=None):
        """The small copy, or other points, placed with p."""
        return _transform(p, self.V if verts is None else verts, self.centre, self.size, self.band_axis)

    def cost(self, p, s):
        """What the fit makes small: the outline distance, without the worst 20 % of frames."""
        # a few cameras can be wrong, and with a plain mean they would pull the model away from the good frames
        d = np.sort(s.chamfer(self.place(p), self.F, cull=self.cull))
        return d[:max(1, int(np.ceil((1 - TRIM) * len(d))))].mean()


def _search(fit, up, mesh_up, max_tilt_deg, quick, log):
    """Find the turn: hundreds tried on 6 frames, the best few refined on 8; best first."""
    # the network picks its own axes, so there is no good first guess for the turn
    coarse = fit.sil.subset(6)
    trials = []
    cos_tilt = np.cos(np.radians(max_tilt_deg))
    for rv in candidate_rotations(n_axes=40, n_spins=8):
        # a can looks the same upside down, so turns that tip the mesh's up more than 60 degrees are skipped
        if up is not None and (Rotation.from_rotvec(rv).as_matrix() @ np.asarray(mesh_up)) @ up < cos_tilt:
            continue
        p = np.concatenate([rv, [np.log(0.9)], np.zeros(3)])
        trials.append((fit.cost(p, coarse), p))
    trials.sort(key=lambda x: x[0])
    log(f"fit: {len(trials)} starting orientations tried")
    mid = fit.sil.subset(8)
    refined = []
    n_start, budget = (6, 220) if quick else (8, 300)    # the right turn is often only 3rd to 5th at first
    for _, p in trials[:n_start]:
        r = minimize(fit.cost, p, args=(mid,), method="Powell",          # Powell needs no gradients
                     options={"xtol": 2e-3, "ftol": 1e-4, "maxfev": budget})
        refined.append((r.fun, r.x))
    refined.sort(key=lambda x: x[0])
    return refined


def _quick_info(fit, p):
    """What a quick fit reports: its outline match on 12 frames, points on it, and the placed small copy."""
    import trimesh
    many = fit.sil.subset(12)
    X = fit.place(p)
    ious = many.ious(X, fit.F, cull=fit.cull)
    points = trimesh.sample.sample_surface(trimesh.Trimesh(X, fit.F, process=False), 2000, seed=0)[0]
    return {"iou_mean": float(ious.mean()), "iou_min": float(ious.min()), "frames": len(many.frames),
            "points": points.astype(np.float32), "placed": (X.astype(np.float32), fit.F)}


def _polish(fit, refined, bands, log):
    """Polish the best two turns, then add stretch, then a width per height band, then a last pass."""
    many = fit.sil.subset(12)
    best = None
    for _, p in refined[:2]:
        r = minimize(fit.cost, p, args=(many,), method="Powell",
                     options={"xtol": 1e-3, "ftol": 1e-4, "maxfev": 400})
        if best is None or r.fun < best[0]:
            best = (r.fun, r.x)
    p = best[1]
    log(f"fit: orientation found, outline distance {best[0]:.3f}")
    p = np.concatenate([p, np.zeros(3)])       # stretch along the mesh's own axes: fatter, skinnier, taller
    p = minimize(fit.cost, p, args=(many,), method="Powell",
                 options={"xtol": 1e-3, "ftol": 1e-5, "maxfev": 1500}).x
    # a width per height band fixes too wide at the top or too narrow in the middle;
    # a small penalty keeps the bands near 1 and near their neighbours
    if bands:
        p = np.concatenate([p, np.zeros(bands)])

        def band_cost(q, s):
            b = q[10:]
            return fit.cost(q, s) + 0.05 * np.mean(b ** 2) + 0.2 * np.mean(np.diff(b) ** 2)
        p = minimize(band_cost, p, args=(many,), method="Powell",
                     options={"xtol": 1e-3, "ftol": 1e-5, "maxfev": 2000}).x
        log(f"fit: width per height band {np.round(np.exp(p[10:]), 3).tolist()} (bottom to top)")
    return minimize(fit.cost, p, args=(fit.sil,), method="Powell",
                    options={"xtol": 1e-3, "ftol": 1e-5, "maxfev": 400}).x


def _apply_and_score(fit, mesh, p, poses, K, masks, score_faces, mesh_up, log):
    """The full mesh placed with p, scored on every frame with a copy as fine as the exported model."""
    # scoring the fine copy, not the 800 triangle one, so a thin part the small copy lost still counts
    import trimesh
    full_sil = SilhouetteSet(poses, K, masks, max_frames=10 ** 6)
    Vfull = (np.asarray(mesh.vertices) - fit.c0) / fit.d0
    fitted = trimesh.Trimesh(fit.place(p, Vfull), np.asarray(mesh.faces), process=False)
    scored = reduced(fitted, score_faces)
    Xs, Fs = np.asarray(scored.vertices), np.asarray(scored.faces)
    ious = full_sil.ious(Xs, Fs)
    shape_gap = outline_shape_gap(full_sil, Xs, Fs, ious, cull=False)
    stretch_xyz = np.exp(p[7:10]) if len(p) >= 10 else np.ones(3)
    good = ious >= AGREES
    if good.sum() < len(ious) / 2:   # most frames missed means the fit failed, not the frames
        good[:] = True
    info = {
        "iou_mean": float(ious.mean()),
        "iou_min": float(ious.min()),
        # frames the model misses: the camera or the mask is wrong there
        "bad_frames": [f for f, g in zip(full_sil.frames, good) if not g],
        "iou_good": float(ious[good].mean()),
        "frames": len(full_sil.frames),
        **shape_gap,
        "stretch": [round(float(v), 3) for v in stretch_xyz / np.cbrt(np.prod(stretch_xyz))],
        # where the mesh's own up axis points in the world
        "mesh_up_world": Rotation.from_rotvec(p[:3]).as_matrix() @ np.asarray(mesh_up, float),
    }
    log(f"fit: mean IoU {info['iou_mean']:.2f} (worst frame {info['iou_min']:.2f}) on {info['frames']} frames, "
        f"stretch {info['stretch']}")
    if info["bad_frames"]:
        log(f"fit: {len(info['bad_frames'])} frames do not agree with the others (camera pose or mask "
            f"wrong there, ignored by the fit): {info['bad_frames']}")
    return fitted, info


def outline_shape_gap(sil, X, faces, ious, cull, max_frames=24):
    """How the outline's shape differs from the mask's, beyond the overlap; negative means more hollow."""
    # the overlap hardly changes when a handle or a gap is missing, the solidity does
    good = [i for i in range(len(sil.frames)) if ious[i] >= AGREES]
    if len(good) > max_frames:
        good = [good[j] for j in np.linspace(0, len(good) - 1, max_frames).round().astype(int)]
    gaps = []
    for i in good:
        a, b = describe(sil.render(X, faces, i, cull)), describe(sil.masks[i])
        if a is not None and b is not None:
            gaps.append(a["solidity"] - b["solidity"])
    return {"solidity_gap": float(np.median(gaps)) if gaps else 0.0}


def refine_frame_pose(X, F, pose, K, mask, starts=(), budget=300):
    """One frame's camera moved so the fitted model's outline matches its mask, and the match."""
    # it also starts from the neighbours' cameras, since a camera that drifted far is often closer to those
    sil = SilhouetteSet({0: pose}, K, {0: mask})
    out = None
    for R0, t0 in [pose, *starts]:
        R0, t0 = np.asarray(R0, float), np.asarray(t0, float)
        depth = float(np.median((X @ R0.T + t0)[:, 2]))
        if depth <= 0:
            continue

        def at(p):
            dR = Rotation.from_rotvec(p[:3]).as_matrix()
            return dR @ R0, dR @ t0 + p[3:] * depth

        def cost(p):
            sil.R[0], sil.t[0] = at(p)
            return sil.chamfer(X, F)[0]
        r = minimize(cost, np.zeros(6), method="Powell", options={"xtol": 1e-3, "ftol": 1e-4, "maxfev": budget})
        sil.R[0], sil.t[0] = at(r.x)
        iou = float(sil.ious(X, F)[0])
        if out is None or iou > out[2]:
            out = (sil.R[0].copy(), sil.t[0].copy(), iou)
    return out


def refine_bad_frames(mesh, poses, K, masks, bad, good_iou, faces=2000, log=print):
    """Corrected cameras for the frames that disagreed with the model, where that works; the rest stay out."""
    small = reduced(mesh, faces)
    X, F = np.asarray(small.vertices, float), np.asarray(small.faces)
    good = sorted(f for f in poses if f not in bad)
    fixed = {}
    for f in sorted(bad):
        if f not in masks or not masks[f].any():
            continue
        before = [g for g in good if g < f][-1:]
        after = [g for g in good if g > f][:1]
        res = refine_frame_pose(X, F, poses[f], K, masks[f], starts=[poses[g] for g in before + after])
        if res is not None and res[2] >= good_iou - REFINE_MARGIN:     # nearly as good as the frames that agreed
            fixed[f] = (res[0], res[1])
    log(f"   camera poses corrected for {len(fixed)} of {len(bad)} frames that disagreed "
        f"(their outline now matches the model); {len(bad) - len(fixed)} left out")
    return fixed
