"""Colours from the video: the frames are projected onto the model and saved as a texture image.

Each triangle takes its colour from one frame that sees it well, so details stay sharp; unseen parts take
their neighbours' colour.
"""
import numpy as np
import cv2

from .geometry import camera_center
from .maskcheck import posed_frames

TOL = 0.01          # a spot counts as seen if at most 1 % of the model's size behind the surface
EDGE_PX = (2, 8)    # near the mask's edge the background mixes in, so the weight grows from 2 to 8 pixels inside
SMOOTH = 0.3        # how much a triangle prefers its neighbours' frame
MAX_FRAMES = 24     # frames projected at most (spread over the video)


def to_world(world_V, upright_V, final_V):
    """The finished model put back exactly where the cameras saw it, by undoing the table step's turn."""
    from scipy.spatial import cKDTree
    world_V, upright_V = np.asarray(world_V, float), np.asarray(upright_V, float)
    size = float(np.linalg.norm(np.ptp(world_V, axis=0)))
    keep = np.ones(len(world_V), bool)
    for _ in range(3):                         # the turn from the points the table step did not move
        a, b = world_V[keep], upright_V[keep]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((b - cb).T @ (a - ca))
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        t = cb - ca @ R.T
        res = np.linalg.norm(world_V @ R.T + t - upright_V, axis=1)
        keep = res < 1e-4 * size
        if keep.sum() < 10:
            keep = res <= np.percentile(res, 50)
    # the bottom and the reduction can shift the model a little in height; the upper part tells by how much
    tree = cKDTree(upright_V)
    z = final_V[:, 2]
    upper = final_V[z > z.min() + 0.3 * np.ptp(z)]
    shifts = np.linspace(-0.03, 0.03, 61) * np.ptp(z)
    dz = shifts[np.argmin([tree.query(upper - [0, 0, s])[0].mean() for s in shifts])]
    return (np.asarray(final_V, float) - [0, 0, dz] - t) @ R


def atlas(V, F, size=2048, pad=2):
    """Unfold the surface onto one square image, and which triangle each texel belongs to."""
    # xatlas cuts it into a few big pieces with little stretch, so a label stays readable and seams are few
    import xatlas
    a = xatlas.Atlas()
    a.add_mesh(np.asarray(V, np.float32), np.asarray(F, np.uint32))
    po = xatlas.PackOptions()
    po.resolution = size
    po.padding = 2 * pad                        # a gap between pieces, filled with their edge colours so no seams show
    po.bilinear = True
    a.generate(xatlas.ChartOptions(), po)
    vmap, idx, uv = a[0]
    if a.atlas_count != 1 or not np.array_equal(vmap[idx], F):
        return _triangle_atlas(V, F, size, pad)  # the pieces did not fit one image
    wh = np.array([a.width, a.height], float)
    flat = uv[idx] * wh / wh.max() * size       # the same scale both ways, so nothing is stretched
    return flat, _rasterise(flat, size, pad)


def _rasterise(flat, size, pad):
    """Which triangle each texel belongs to, with a border of a few texels around each."""
    ids = np.zeros((size, size), np.int32)
    for j in range(len(flat)):                  # drawn at a sixteenth of a pixel precision
        cv2.fillConvexPoly(ids, np.round((flat[j] - 0.5) * 16).astype(np.int32), int(j + 1), cv2.LINE_8, 4)
    # the border: empty texels near a triangle take the nearest triangle
    from scipy.ndimage import distance_transform_edt
    dist, (iy, ix) = distance_transform_edt(ids == 0, return_indices=True)
    near = (ids == 0) & (dist <= pad + 1)
    ids[near] = ids[iy[near], ix[near]]
    return ids


def _triangle_atlas(V, F, size=2048, pad=2):
    """The fallback unfolding: every triangle laid flat on its own, packed in rows."""
    T = V[F]
    n = len(F)
    edges = np.stack([np.linalg.norm(T[:, (k + 1) % 3] - T[:, k], axis=1) for k in range(3)], 1)
    k = edges.argmax(1)                         # the longest edge as the base, so the third corner lies between its ends
    i0, i1, i2 = k, (k + 1) % 3, (k + 2) % 3
    r = np.arange(n)
    A, B, C = T[r, i0], T[r, i1], T[r, i2]
    L = np.linalg.norm(B - A, axis=1)
    ex = (B - A) / np.maximum(L, 1e-12)[:, None]
    x2 = ((C - A) * ex).sum(1)
    y2 = np.linalg.norm(C - A - x2[:, None] * ex, axis=1)
    order = np.argsort(-y2)                     # tallest first, so each row has similar heights

    def pack(s):
        """Where each triangle goes at scale s, or None if they do not fit."""
        w = np.ceil(L * s) + 2 * pad + 1
        h = np.ceil(y2 * s) + 2 * pad + 1
        pos = np.zeros((n, 2))
        x = y = row = 0.0
        for j in order:
            if x + w[j] > size:
                x, y, row = 0.0, y + row, 0.0
            if y + h[j] > size:
                return None
            pos[j] = x, y
            x += w[j]
            row = max(row, h[j])
        return pos

    s = np.sqrt(0.9 * size * size / max((L * y2).sum(), 1e-12))   # start at 90 % full, shrink until they fit
    pos = pack(s)
    while pos is None:
        s *= 0.95
        pos = pack(s)
    flat = np.zeros((n, 3, 2))
    off = pos + pad
    flat[r, i0] = off
    flat[r, i1] = off + np.stack([L * s, np.zeros(n)], 1)
    flat[r, i2] = off + np.stack([x2 * s, y2 * s], 1)
    return flat, _rasterise(flat, size, pad)


def _texel_points(V, F, flat, ids):
    """The 3D point and triangle of every used texel."""
    yy, xx = np.nonzero(ids)
    tri = ids[yy, xx] - 1
    p = np.stack([xx + 0.5, yy + 0.5], 1)
    a, b, c = flat[tri, 0], flat[tri, 1], flat[tri, 2]
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-12)
    bv = (d11 * d20 - d01 * d21) / den
    bw = (d00 * d21 - d01 * d20) / den
    bary = np.clip(np.stack([1 - bv - bw, bv, bw], 1), 0, None)   # border texels use the triangle's nearest point
    bary /= bary.sum(1, keepdims=True)
    X = (V[F[tri]] * bary[:, :, None]).sum(1)
    return X, tri, (yy, xx)


def _sample(img, u, v, width=4096):
    """Colours at positions between pixels, blended from the four around."""
    # OpenCV takes at most 32767 per row, so the points are laid out in rows of 4096
    n = len(u)
    if n == 0:
        return np.zeros((0, 3), np.float32)
    rows = -(-n // width)
    mu = np.zeros(rows * width, np.float32)
    mv = np.zeros(rows * width, np.float32)
    mu[:n], mv[:n] = u, v
    out = cv2.remap(img, mu.reshape(rows, width), mv.reshape(rows, width), cv2.INTER_LINEAR)
    return out.reshape(-1, 3)[:n].astype(np.float32)


def depth_buffer(V, F, R, t, K, shape):
    """How far the nearest surface is at every pixel, to know what is hidden."""
    cam = V @ R.T + t
    z = cam[:, 2]
    uv = cam[:, :2] / np.maximum(z[:, None], 1e-9) * [K[0, 0], K[1, 1]] + K[:2, 2]
    T = cam[F]
    normal = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    front = ((normal * T.mean(1)).sum(1) < 0) & (z[F] > 0).all(1)   # facing the camera, in front of it
    ids = np.zeros(shape, np.int32)
    tri_z = z[F].mean(1)
    for j in np.flatnonzero(front)[np.argsort(-tri_z[front])]:       # drawn far to near, so the near one wins
        cv2.fillConvexPoly(ids, np.round((uv[F[j]] - 0.5) * 16).astype(np.int32), int(j + 1), cv2.LINE_8, 4)
    # the exact depth where each pixel's ray meets its triangle; one depth per triangle would hide slanted ones
    n = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    c = (n * T[:, 0]).sum(1)
    yy, xx = np.nonzero(ids)
    j = ids[yy, xx] - 1
    ray = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones(len(xx))], 1)
    den = (n[j] * ray).sum(1)
    zbuf = np.full(shape, np.inf, np.float32)
    zbuf[yy, xx] = np.where(np.abs(den) > 1e-9, c[j] / np.where(np.abs(den) > 1e-9, den, 1), z[F[j]].min(1))
    return zbuf


def _scores(X, N, V, F, R, t, K, mask, tol, zbuf=None):
    """How well one frame sees each texel: facing it, not hidden, well inside the mask."""
    h, w = mask.shape
    cam = X @ R.T + t
    z = cam[:, 2]
    u = cam[:, 0] / np.maximum(z, 1e-9) * K[0, 0] + K[0, 2]
    v = cam[:, 1] / np.maximum(z, 1e-9) * K[1, 1] + K[1, 2]
    idx = np.flatnonzero((z > 0) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1))
    if zbuf is None:
        zbuf = depth_buffer(V, F, R, t, K, (h, w))
    ui, vi = np.round(u[idx]).astype(int), np.round(v[idx]).astype(int)
    inside = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    seen = z[idx] <= zbuf[vi, ui] + tol
    to_cam = camera_center(R, t) - X[idx]
    facing = (N[idx] * to_cam).sum(1) / np.maximum(np.linalg.norm(to_cam, axis=1), 1e-12)
    edge = np.clip((inside[vi, ui] - EDGE_PX[0]) / (EDGE_PX[1] - EDGE_PX[0]), 0, 1)
    score = np.where(seen & (facing > 0.1), facing ** 2 * edge, 0).astype(np.float32)   # seen straight on scores most
    use = score > 0
    return idx[use], u[idx[use]], v[idx[use]], score[use], zbuf


AGREE_FRAMES = 16       # frames compared by colour_agreement
AGREE_POINTS = 3000     # points on the surface it compares


def colour_agreement(V, F, images, poses, K, masks, frames=AGREE_FRAMES, points=AGREE_POINTS):
    """How much the frames disagree on the model's colours with these cameras; lower is better, None if unsure."""
    # with wrong cameras a label lands in different places, so the colours disagree even when the outlines match
    import trimesh
    mesh = trimesh.Trimesh(np.asarray(V, float), np.asarray(F), process=False)
    X, tri = trimesh.sample.sample_surface(mesh, points, seed=0)
    N = mesh.face_normals[tri]
    usable = posed_frames(poses, masks, frames)
    tol = TOL * float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))
    seen = np.full((len(X), len(usable), 3), np.nan, np.float32)
    for k, f in enumerate(usable):
        R, t = poses[f]
        idx, u, v, score, _ = _scores(X, N, mesh.vertices, mesh.faces, R, t, K, masks[f], tol)
        good = score > 0.3
        lab = cv2.cvtColor(images[f], cv2.COLOR_BGR2LAB)
        seen[idx[good], k] = _sample(lab, u[good], v[good])
    count = (~np.isnan(seen[:, :, 0])).sum(1)
    keep = count >= 3
    if keep.sum() < 50:
        return None
    s = seen[keep] * np.array([0.5, 1.0, 1.0], np.float32)     # lightness counts half, since the light changes
    spread = np.nanmedian(np.linalg.norm(s - np.nanmedian(s, axis=1, keepdims=True), axis=2), axis=1)
    return float(np.median(spread))


def choose_views(scores, adjacency, smooth=SMOOTH, rounds=10):
    """One frame per triangle, seen well and the same as its neighbours where that costs little; minus 1 if unseen."""
    # blending frames a few pixels apart would show a logo twice; one frame per area keeps it sharp
    label = scores.argmax(1)
    seen = scores.max(1) > 0
    a, b = adjacency[:, 0], adjacency[:, 1]
    n, m = scores.shape
    for _ in range(rounds):                      # each round every triangle picks again, looking at its neighbours
        votes = np.zeros((n, m), np.float32)
        np.add.at(votes, (a, label[b]), 1)
        np.add.at(votes, (b, label[a]), 1)
        cost = -scores + smooth * (votes.sum(1, keepdims=True) - votes)
        cost[scores <= 0] = np.inf               # never a frame that does not see the triangle
        new = np.where(seen, cost.argmin(1), -1)
        if (new == label).all():
            break
        label = new
    return np.where(seen, label, -1)


def bake(V, F, images, poses, K, masks, size=2048, log=print, info=None):
    """The texture image, where each triangle is in it, and the share of the surface the video saw."""
    import trimesh
    flat, ids = atlas(V, F, size)
    X, tri, (yy, xx) = _texel_points(V, F, flat, ids)
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    N = N[tri]
    tol = TOL * float(np.linalg.norm(np.ptp(V, axis=0)))
    frames = posed_frames(poses, masks, MAX_FRAMES)      # 24 spread over the video: every side, less work
    n = len(F)
    texels = np.maximum(np.bincount(tri, minlength=n), 1)
    tri_score = np.zeros((n, len(frames)), np.float32)
    zbufs = []
    for k, f in enumerate(frames):               # pass 1: how well each frame sees each triangle
        R, t = poses[f]
        idx, _, _, score, zbuf = _scores(X, N, V, F, R, t, K, masks[f], tol)
        zbufs.append(zbuf)
        tri_score[:, k] = np.bincount(tri[idx], weights=score, minlength=n) / texels
    adjacency = trimesh.Trimesh(V, F, process=False).face_adjacency
    label = choose_views(tri_score, adjacency)
    colour = np.zeros((len(X), 3), np.float32)
    done = np.zeros(len(X), bool)
    fb_w = np.zeros(len(X), np.float32)          # in case the chosen frame misses a texel: its own best frame
    fb_c = np.zeros((len(X), 3), np.float32)
    for k, f in enumerate(frames):               # pass 2: colours
        R, t = poses[f]
        idx, u, v, score, _ = _scores(X, N, V, F, R, t, K, masks[f], tol, zbufs[k])
        if not len(idx):
            continue
        col = _sample(images[f], u, v)
        mine = label[tri[idx]] == k
        colour[idx[mine]] = col[mine]
        done[idx[mine]] = True
        better = score > fb_w[idx]
        fb_w[idx[better]] = score[better]
        fb_c[idx[better]] = col[better]
    use_fb = ~done & (fb_w > 0)
    colour[use_fb] = fb_c[use_fb]
    seen = done | use_fb
    # unseen texels take their triangle's colour; unseen triangles (the bottom) take their neighbours'
    tri_sum = np.zeros((n, 3))
    tri_cnt = np.zeros(n)
    np.add.at(tri_sum, tri[seen], colour[seen])
    np.add.at(tri_cnt, tri[seen], 1)
    has = tri_cnt > 0
    tri_col = np.zeros((n, 3))
    tri_col[has] = tri_sum[has] / tri_cnt[has, None]
    for _ in range(n):
        if has.all():
            break
        grow = np.zeros((n, 3))
        cnt = np.zeros(n)
        for a, b in ((adjacency[:, 0], adjacency[:, 1]), (adjacency[:, 1], adjacency[:, 0])):
            m = has[b] & ~has[a]
            np.add.at(grow, a[m], tri_col[b[m]])
            np.add.at(cnt, a[m], 1)
        new = cnt > 0
        if not new.any():
            tri_col[~has] = tri_col[has].mean(0) if has.any() else 128
            has[:] = True
            break
        tri_col[new] = grow[new] / cnt[new, None]
        has |= new
    colour[~seen] = tri_col[tri[~seen]]
    texture = np.zeros((size, size, 3), np.uint8)
    texture[yy, xx] = np.clip(colour, 0, 255).astype(np.uint8)
    share = float(seen.mean())
    if info is not None:
        info["face_seen"] = np.bincount(tri[seen], minlength=n) / np.maximum(np.bincount(tri, minlength=n), 1)
    log(f"texture: {len(frames)} frames projected, {seen.mean():.0%} of the surface seen, "
        f"the rest coloured from its neighbours")
    return texture, flat, share


def textured_mesh(V, F, flat, texture_bgr):
    """The model with its texture attached."""
    import trimesh
    from PIL import Image
    size = texture_bgr.shape[0]
    verts = V[F].reshape(-1, 3)
    faces = np.arange(len(verts)).reshape(-1, 3)
    uv = flat.reshape(-1, 2) / size
    uv[:, 1] = 1 - uv[:, 1]                     # texture maps count rows from the bottom
    image = Image.fromarray(np.ascontiguousarray(texture_bgr[:, :, ::-1]))
    return trimesh.Trimesh(verts, faces, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv, image=image))


def face_colours(flat, texture_bgr):
    """One colour per triangle, for the preview picture."""
    c = flat.mean(1).round().astype(int).clip(0, texture_bgr.shape[0] - 1)
    return texture_bgr[c[:, 1], c[:, 0], ::-1]
