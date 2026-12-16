"""Step 6, the table: find it in the 3D points and stand the model on it, adding nothing.

The seen surface is never changed here; smoothing it against the outlines also removed small details like a pull tab.
"""
from typing import NamedTuple

import numpy as np

from .geometry import camera_centers, plane_axes


def _ransac_plane(points, tol, iterations, seed, orient):
    """RANSAC: the plane through the most points, tried from random triples; orient may turn or reject each one."""
    rng = np.random.default_rng(seed)
    best = (0, None, None)
    for _ in range(iterations):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        plane = orient(n, -n @ a)
        if plane is None:
            continue
        count = int((np.abs(points @ plane[0] + plane[1]) < tol).sum())
        if count > best[0]:
            best = (count, *plane)
    return best


def _polish(points, n, d, tol):
    """The plane fitted exactly through the points that agreed, facing the same way."""
    inl = points[np.abs(points @ n + d) < tol]
    centroid = inl.mean(axis=0)
    _, _, vt = np.linalg.svd(inl - centroid)
    n2 = vt[2] if vt[2] @ n > 0 else -vt[2]
    return n2, float(-n2 @ centroid)


def find_support_plane(points, mesh, poses, iterations=3000, seed=0, touch=0.15, min_points=150):
    """The surface the object stands on, at any angle, or None."""
    # in almost every video the biggest flat surface near the object is the table, with the cameras above it
    V = np.asarray(mesh.vertices)
    c = mesh.bounding_box.centroid
    size = float(np.linalg.norm(mesh.extents))
    near = points[np.linalg.norm(points - c, axis=1) < 2.0 * size]
    if len(near) < 50:
        return None
    cams = camera_centers(poses)
    tol = 0.006 * size

    def orient(n, d):
        """Accepted only with all cameras on one side (that side is up) and the object reaching down to it."""
        side = cams @ n + d
        if not ((side > 0).all() or (side < 0).all()):     # cameras on both sides
            return None
        if side[0] < 0:
            n, d = -n, -d
        h = V @ n + d
        if np.median(h) <= 0 or h.min() > touch * size or h.min() < -touch * size:
            return None
        return n, d

    count, n, d = _ransac_plane(near, tol, iterations, seed, orient)
    if count < min_points:                                 # a few points can lie on any plane
        return None
    n2, d2 = _polish(near, n, d, tol)
    return n2, d2, count


def find_table(points, mesh, up, max_tilt_deg=35, iterations=2000, seed=0, poses=None):
    """The table among the points just below the model, at most 35 degrees from up, or None."""
    # the floor is rarely exactly square to the circle the phone walked, so some tilt is allowed
    V = np.asarray(mesh.vertices)
    cams = camera_centers(poses) if poses else None
    c = mesh.bounding_box.centroid
    h = (V - c) @ up
    size = float(h.max() - h.min())
    rel = points - c
    ph = rel @ up
    radial = np.linalg.norm(rel - np.outer(ph, up), axis=1)
    near = points[(ph < h.min() + 0.15 * size) & (ph > h.min() - 0.5 * size) & (radial < 2.0 * size)]
    if len(near) < 30:
        return None
    tol = 0.01 * size
    cos_max = np.cos(np.radians(max_tilt_deg))

    def orient(n, d):
        """Turned to face up; rejected if too tilted or the cameras are not above it."""
        if n @ up < 0:
            n, d = -n, -d
        if n @ up < cos_max:
            return None
        # a filmed table is never above the phone, so 90 % of the cameras must be above it
        if cams is not None and np.mean(cams @ n + d > 0) < 0.9:
            return None
        return n, d

    count, n, d = _ransac_plane(near, tol, iterations, seed, orient)
    if count < 30:
        return None
    n, d = _polish(near, n, d, tol)
    if cams is not None and np.mean(cams @ n + d > 0) < 0.9:
        return None
    return n, d, count


def straighten(mesh, plane, min_elongation=1.5, max_lean_deg=25, log=print):
    """Stand a tall object (a can, a bottle) straight up from its table; other shapes stay as they are."""
    # the network copies the tilt in the picture and the fit keeps a few degrees of it
    import trimesh
    from scipy.spatial.transform import Rotation
    n, d = plane
    pts = mesh.sample(20000, seed=0)
    c = pts.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov((pts - c).T))
    axis = evecs[:, 2] if evecs[:, 2] @ n > 0 else -evecs[:, 2]
    elongation = np.sqrt(evals[2] / max(evals[1], 1e-12))
    lean = np.degrees(np.arccos(np.clip(axis @ n, -1, 1)))
    # only clearly tall shapes (1.5 times longer than wide) that lean less than 25 degrees
    if elongation < min_elongation or lean > max_lean_deg or lean < 0.5:
        return mesh
    rot = Rotation.align_vectors([n], [axis])[0].as_matrix()
    V = np.asarray(mesh.vertices)
    pivot = c - (c @ n + d) * n                            # the point of the table under the centre
    V = (V - pivot) @ rot.T + pivot
    log(f"straightened: the long axis leaned {lean:.0f} degrees from the table's normal")
    return trimesh.Trimesh(V, mesh.faces, process=False)


def rest_on_bottom(mesh, plane, max_turn_deg=35, min_area=0.03, log=print):
    """Turn the model so its own flat bottom lies on the table, or leave it."""
    # the flat bottom: the biggest group of downward triangles facing the same way, at least 3 % of the surface
    import trimesh
    from scipy.spatial.transform import Rotation
    n, d = plane
    N = mesh.face_normals
    A = mesh.area_faces
    down = -np.asarray(n)
    cand = (N @ down) > np.cos(np.radians(50))
    if not cand.any():
        return mesh
    m = (N[cand] * A[cand, None]).sum(axis=0)
    m /= np.linalg.norm(m)
    for _ in range(3):                                     # settle on the dominant direction
        sel = cand & ((N @ m) > np.cos(np.radians(12)))
        if not sel.any():
            return mesh
        m = (N[sel] * A[sel, None]).sum(axis=0)
        m /= np.linalg.norm(m)
    if A[sel].sum() < min_area * A.sum():
        return mesh
    turn = np.degrees(np.arccos(np.clip(m @ down, -1, 1)))
    if turn < 1 or turn > max_turn_deg:                   # a turn over 35 degrees is not trusted
        return mesh
    rot = Rotation.align_vectors([down], [m])[0].as_matrix()
    pivot = (mesh.triangles_center[sel] * A[sel, None]).sum(axis=0) / A[sel].sum()
    V = (np.asarray(mesh.vertices) - pivot) @ rot.T + pivot
    log(f"rests on its flat bottom: turned {turn:.0f} degrees so the bottom lies on the table")
    return trimesh.Trimesh(V, mesh.faces, process=False)


def _section_radius(mesh, n, origin, e1, e2):
    """How wide the mesh is at one height: the radius of a circle with the cut's area, or 0."""
    from scipy.spatial import ConvexHull
    import trimesh
    seg = trimesh.intersections.mesh_plane(mesh, plane_normal=n, plane_origin=origin)
    if len(seg) < 3:
        return 0.0
    p = seg.reshape(-1, 3) - origin
    try:
        return float(np.sqrt(ConvexHull(np.column_stack([p @ e1, p @ e2])).volume / np.pi))
    except Exception:                                      # all points on a line
        return 0.0


def _boundary_loops(faces):
    """The open edges of a mesh joined into closed loops, or None if they do not form simple loops."""
    from collections import Counter, defaultdict
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    count = Counter(map(tuple, e))
    nxt = defaultdict(list)
    for a, b in (k for k, c in count.items() if c == 1):
        nxt[a].append(b)
        nxt[b].append(a)
    if any(len(v) != 2 for v in nxt.values()):
        return None
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            a, b = nxt[cur]
            step = a if a != prev else b
            if step == start:
                break
            if step in seen:
                return None
            loop.append(step)
            seen.add(step)
            prev, cur = cur, step
        loops.append(loop)
    return loops


def _part_above(V, F, h, cut):
    """The part of the mesh above the cut; triangles through it are split, sharing one new point per edge."""
    above = h > cut
    newV, edge_vertex = [], {}

    def on_cut(a, b):
        """The new point where edge a b crosses the cut, made once."""
        key = (min(a, b), max(a, b))
        if key not in edge_vertex:
            t = (cut - h[a]) / (h[b] - h[a])
            edge_vertex[key] = len(V) + len(newV)
            newV.append(V[a] + t * (V[b] - V[a]))
        return edge_vertex[key]

    out = [F[above[F].all(axis=1)]]
    for tri in F[above[F].sum(axis=1) == 1]:
        k = int(np.argmax(above[tri]))
        a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
        out.append([[a, on_cut(a, b), on_cut(a, c)]])
    for tri in F[above[F].sum(axis=1) == 2]:
        k = int(np.argmin(above[tri]))
        c, a, b = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]      # c below, a and b above
        pbc, pca = on_cut(b, c), on_cut(c, a)
        out.append([[a, b, pbc], [a, pbc, pca]])
    F2 = np.vstack([np.asarray(x, np.int64).reshape(-1, 3) for x in out])
    V2 = np.vstack([V, np.asarray(newV).reshape(-1, 3)])
    used = np.unique(F2)
    remap = np.full(len(V2), -1)
    remap[used] = np.arange(len(used))
    return V2[used], remap[F2]


def _triangulate(P):
    """Fill a flat outline with triangles by cutting off one corner (an ear) at a time; None if stuck."""
    P = np.asarray(P, float)
    idx = list(range(len(P)))
    x, y = P[:, 0], P[:, 1]
    if np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) < 0:   # make it counter-clockwise
        idx.reverse()
    tris = []
    while len(idx) > 3:
        I = np.asarray(idx)
        a, b, c = P[np.roll(I, 1)], P[I], P[np.roll(I, -1)]
        turn = (b[:, 0] - a[:, 0]) * (c[:, 1] - b[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - b[:, 0])
        reflex = P[I[turn < 0]]
        for k in np.argsort(-turn):                         # the most convex corners first
            if turn[k] < 0:
                return None
            if len(reflex):                                 # no corner pointing in may lie inside
                A, B, C = a[k], b[k], c[k]
                d1 = (B[0] - A[0]) * (reflex[:, 1] - A[1]) - (B[1] - A[1]) * (reflex[:, 0] - A[0])
                d2 = (C[0] - B[0]) * (reflex[:, 1] - B[1]) - (C[1] - B[1]) * (reflex[:, 0] - B[0])
                d3 = (A[0] - C[0]) * (reflex[:, 1] - C[1]) - (A[1] - C[1]) * (reflex[:, 0] - C[0])
                other = (np.abs(reflex - A).sum(axis=1) > 1e-12) & (np.abs(reflex - C).sum(axis=1) > 1e-12)
                if np.any(other & (d1 >= -1e-12) & (d2 >= -1e-12) & (d3 >= -1e-12)):
                    continue                                # inside or on its edge: not an ear
            tris.append((idx[(k - 1) % len(idx)], idx[k], idx[(k + 1) % len(idx)]))
            del idx[k]
            break
        else:
            return None
    tris.append(tuple(idx))
    return np.asarray(tris, np.int64)


def flat_bottom(mesh, plane, max_height=0.20, max_wall_deg=25, span=0.05, width_share=0.7, max_gap=0.04,
                log=print):
    """For straight sided objects, cut off the invented tip of the unseen bottom flat; None otherwise."""
    # the underside is never filmed, so the network invents it, often pointed; nothing is added, only the tip goes
    import trimesh
    n, d = plane
    n = np.asarray(n, float)
    V = np.asarray(mesh.vertices, float)
    h = V @ n + d
    top, low = float(h.max()), float(h.min())
    if top <= 0 or low < -0.02 * top:                      # through the table: not this case
        return None
    e1, e2 = plane_axes(n)
    size = top - low                                       # the model's own height
    step, steps = 0.01 * size, int(round(span / 0.01))
    levels = np.arange(low + step, low + max_height * size + steps * step + 1e-9, step)
    radius = [_section_radius(mesh, n, (lv - d) * n, e1, e2) for lv in levels]
    slope = np.tan(np.radians(max_wall_deg))
    wall = None
    # going up from the bottom, the walls start where they rise almost straight for a while
    for k in range(len(levels) - steps):
        r = radius[k:k + steps + 1]
        if (min(r) > 0 and levels[k] <= low + max_height * size
                and all(abs(r[j + 1] - r[j]) <= slope * step for j in range(steps))):
            wall = k
            break
    if wall is None:
        return None                                        # round shapes like an orange have no straight wall
    # cut where the model is already 70 % as wide as its walls, so its own curve runs into the flat bottom
    k = next(j for j in range(wall + 1) if radius[j] >= width_share * radius[wall])
    if k == 0:                                             # wide right from the bottom: no tip to cut off
        return None
    cut = float(levels[k])
    while np.any(np.abs(h - cut) < 1e-7 * top):           # no vertex exactly on the cut
        cut += 1e-6 * top
    Va, Fa = _part_above(V, np.asarray(mesh.faces), h, cut)
    loops = _boundary_loops(Fa)
    if not loops:
        return None
    ha = Va @ n + d
    if not all(np.all(np.abs(ha[lp] - cut) < 1e-6 * top) for lp in loops):
        return None                                        # other holes: not a clean cut
    flat2d = lambda X: np.column_stack([X @ e1, X @ e2])
    areas = [abs(np.sum((q := flat2d(Va[lp]))[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1))) / 2
             for lp in loops]
    main = int(np.argmax(areas))
    if any(a > 0.05 * areas[main] for j, a in enumerate(areas) if j != main):
        return None                                        # a second foot (or a ring): not one base
    faces = [Fa]
    for lp in loops:                                       # each cut closed flat (a small bump of the tip too)
        p = np.asarray(lp)
        t = _triangulate(flat2d(Va[p]))
        if t is None:
            return None
        faces.append(p[t])
    out = trimesh.Trimesh(Va, np.vstack(faces), process=False)
    trimesh.repair.fix_winding(out)
    if not out.is_watertight:
        return None
    if out.volume < 0:
        out.invert()
    lost = (cut - low) / size
    log(f"flat bottom: the unseen tip ({lost:.0%} of the height) cut off flat, where the model is "
        f"{width_share:.0%} as wide as its walls; nothing added")
    return out, cut <= max_gap * size, lost


def reach_table(mesh, plane, log=print, max_gap=0.04, max_below=0.15):
    """Bring the model's bottom down (or up) to just touch the table, flattening and adding nothing."""
    # the bottom edge is never seen clearly, so the guess often floats a little above the table or dips into it
    import trimesh
    n, d = plane
    V = np.asarray(mesh.vertices, float).copy()
    h = V @ n + d                                          # height above the table
    size = float(h.max() - h.min())
    gap = float(h.min())
    if gap > max_gap * size or gap < -max_below * size:    # too far away to be its table
        where = "above" if gap > 0 else "below"
        log(f"table: the model is {abs(gap) / size:.0%} of its height {where} it; not its table, left as is")
        return mesh, None
    band = max(0.15 * size, 3 * abs(gap))                  # wide enough to stay smooth
    w = np.clip(1 - (h - h.min()) / band, 0, 1)            # 1 at the bottom, 0 above the band
    V -= np.outer(w * gap, n)                              # the lower a point, the more it moves
    out = trimesh.Trimesh(V, mesh.faces, process=False)
    how = "stretched down" if gap >= 0 else "eased up"
    log(f"table: bottom {how} {abs(gap) / size:.1%} of the height to touch it (shape not flattened)")
    return out, {"gap": gap / size}


TURN_LOSS = 0.01          # a turn or a flat bottom may cost at most this much outline match


def _rigid(V0, V1):
    """The turn and shifts that moved the same points from V0 to V1 (Kabsch)."""
    c0, c1 = V0.mean(axis=0), V1.mean(axis=0)
    u, _, vt = np.linalg.svd((V0 - c0).T @ (V1 - c1))
    return (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt).T, c0, c1


def _small(mesh, faces=2000):
    """A copy with about 2000 triangles: the same outlines, drawn much faster."""
    import pymeshlab as ml
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces)))
    if len(mesh.faces) > faces:
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=faces, preservetopology=False)
    return ms.current_mesh().vertex_matrix(), ms.current_mesh().face_matrix()


def video_agrees(before, after, cams, masks, what, log, rigid=False):
    """True if the video accepts a change made from the shape alone: the outline match drops at most 1 point."""
    # the shape alone can mislead: a plant whose leaves fan out to one side leans while its pot stands straight
    if masks is None or getattr(cams, "K", None) is None:
        return True
    from .fit import SilhouetteSet
    sil = SilhouetteSet(cams.poses, cams.K, masks)
    if not sil.frames:
        return True
    X, F = _small(before)
    a = float(np.mean(sil.ious(X, F)))
    if rigid:                                    # the same small copy, turned the same way
        rot, c0, c1 = _rigid(np.asarray(before.vertices, float), np.asarray(after.vertices, float))
        b = float(np.mean(sil.ious((X - c0) @ rot.T + c1, F)))
    else:
        b = float(np.mean(sil.ious(*_small(after))))
    if b >= a - TURN_LOSS:
        log(f"{what}: the video agrees (outline match {a:.0%} before, {b:.0%} after)")
        return True
    log(f"{what} undone: the video disagrees (outline match {a:.0%} before, {b:.0%} after)")
    return False


class Stood(NamedTuple):
    """The model after the table step."""
    mesh: object           # stood on the table
    up: object             # the world's up direction
    on_table: bool         # its bottom touches the table
    seen: object           # the same model where the cameras saw it (for the colours)


def stand_on_table(run, cams, r, masks=None):
    """Find the table, stand the model upright on it, and fix the unseen bottom; every change checked by the video."""
    final, up, log, sublog = r.final, r.up, run.log, run.sublog
    if r.best.fit is None:
        return Stood(final, up, False, r.final)
    plane = None
    if cams.table_points is not None:            # from the camera finder the jury chose
        pts = cams.table_points
        # first choice: the biggest flat surface the object stands on, which does not depend on how the phone moved
        support = find_support_plane(pts, final, cams.poses)
        if support is not None:
            up = support[0]
            log(f"up direction from the surface the object stands on ({support[2]} points)")
            found = [support]
        else:
            # with a sure up from the level phone, look only along it; the network's up can be far off
            candidates = [up] if r.lvl is not None else [u for u in (r.net_up, up) if u is not None]
            found = [find_table(pts, final, u, max_tilt_deg=35, poses=cams.poses)
                     for u in candidates]
        found = [x for x in found if x is not None]
        plane = max(found, key=lambda x: x[2])[:2] if found else None
    if plane is None:
        log("flat base: no table found under the object; base left as guessed")
        return Stood(final, up, False, r.final)
    tilt = np.degrees(np.arccos(np.clip(plane[0] @ up, -1, 1)))
    log(f"table found ({tilt:.0f} degrees from the estimated up); standing the model on it")
    # a tall object (can, bottle) stands straight up from its table
    before = final

    def turned(after, what):
        """The turned model if the video agrees, else the model before."""
        if after is before or video_agrees(before, after, cams, masks, what, sublog, rigid=True):
            return after
        return before
    final = turned(straighten(final, plane, log=sublog), "straightening")
    if final is before:                          # not a tall object: rest it on its flat bottom
        final = turned(rest_on_bottom(final, plane, log=sublog), "resting on the bottom")
    flat = flat_bottom(final, plane, log=sublog)  # straight sides: the unseen tip cut off flat
    if flat is not None and video_agrees(final, flat[0], cams, masks, "flat bottom", sublog):
        flat, on_table, _ = flat
        # where the cameras saw it: undo the turn (the surface above the cut is unchanged)
        rot, c0, c1 = _rigid(np.asarray(before.vertices, float), np.asarray(final.vertices, float))
        seen = type(flat)((np.asarray(flat.vertices) - c1) @ rot + c0, flat.faces, process=False)
        return Stood(flat, plane[0], on_table, seen)
    on_plane, info = reach_table(final, plane, log=sublog)
    if info is None:                             # far from the model or through it: not its table
        return Stood(before, up, False, r.final)
    return Stood(on_plane, plane[0], True, r.final)
