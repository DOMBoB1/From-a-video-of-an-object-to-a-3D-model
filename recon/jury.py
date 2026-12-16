"""Which cameras to trust. My SfM leads, VGGT is a second opinion, and the video is the judge.

Agree: keep SfM. Disagree: the set whose fitted guesses match the outlines clearly better wins.
"""
import numpy as np

from .geometry import camera_center

AGREE_DEG = 5.0     # median disagreement of the camera turns below this: they agree
OVERRULE = 0.05     # VGGT must match the outlines this much better (IoU) to overrule SfM
MIN_COMMON = 5      # frames both must have placed to compare them
DRIFT_RATIO = 3.0   # far frames disagreeing this many times more than neighbours: SfM drifts
SMOOTH_SPAN = 8.0   # the drift correction is smoothed over the frames spanned divided by this, about 10 of 78 frames
LOOP_TOLERANCE = 0.02   # the closed loop is undone if SfM's own path matches the outlines this much better
COLOUR_MARGIN = 0.15    # when outlines barely differ: the colours must agree this much better (share)


def rotation_disagreement(poses_a, poses_b):
    """How much a and b disagree on the camera's turns, in degrees (median over frame pairs)."""
    common = _common(poses_a, poses_b)
    if common is None:
        return None
    # turns between frames do not depend on each one's own axes or scale, so a and b can be compared
    return float(np.median([_turn(poses_a, poses_b, i, j) for x, i in enumerate(common) for j in common[x + 1:]]))


def _common(pa, pb):
    """Frames both sets placed, or None if fewer than MIN_COMMON."""
    common = sorted(set(pa) & set(pb))
    return common if len(common) >= MIN_COMMON else None


def _turn(pa, pb, i, j):
    """Angle in degrees between the turn from i to j in a and the same turn in b."""
    Ra = pa[i][0] @ pa[j][0].T
    Rb = pb[i][0] @ pb[j][0].T
    # angle of the leftover turn Ra times Rb back, from its trace
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1.0, 1.0))))


def drift(sfm, vggt, near=5):
    """Disagreement in degrees for close frames and for far frames, or None."""
    common = _common(sfm, vggt)
    if common is None:
        return None
    span = common[-1] - common[0]
    pairs = [(i, j) for x, i in enumerate(common) for j in common[x + 1:]]
    a = [_turn(sfm, vggt, i, j) for i, j in pairs if j - i <= near]        # neighbours
    b = [_turn(sfm, vggt, i, j) for i, j in pairs if j - i > span / 3]     # more than a third of the video apart
    if not a or not b:
        return None
    return float(np.median(a)), float(np.median(b))


def drifts(sfm, vggt):
    """True if SfM's path drifted along the orbit."""
    d = drift(sfm, vggt)
    # SfM places each frame from the ones before it, so small errors add up: neighbours agree, far frames do not
    return d is not None and d[1] >= AGREE_DEG and d[1] >= DRIFT_RATIO * max(d[0], 1.0)


def close_loop(sfm, vggt):
    """SfM's cameras with the drift taken out, placed in VGGT's space, or None."""
    from scipy.spatial.transform import Rotation
    common = _common(sfm, vggt)
    if common is None:
        return None
    centre = lambda p, f: camera_center(*p[f])                         # noqa: E731
    A = np.array([centre(sfm, f) for f in common])
    B = np.array([centre(vggt, f) for f in common])
    # Umeyama: the scale, turn and shift that best put SfM's camera centres on VGGT's
    ma, mb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma) / len(A))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    Rg = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / ((A - ma) ** 2).sum() * len(A)
    moved = {f: (R @ Rg.T, s * Rg @ centre(sfm, f) + mb - s * Rg @ ma) for f, (R, _) in sfm.items()}
    # VGGT sees the whole orbit at once, so its frames are anchors: how far each SfM camera is off there
    rv = np.array([Rotation.from_matrix(vggt[a][0].T @ moved[a][0]).as_rotvec() for a in common])
    sigma = max(3.0, (common[-1] - common[0]) / SMOOTH_SPAN)
    out = {}
    for f, (R, C) in moved.items():
        # drift builds up slowly, so the correction is a smooth blend of the nearby anchors, not copied from each one
        w = np.exp(-0.5 * ((np.array(common) - f) / sigma) ** 2)
        w /= w.sum()
        Gf = Rotation.from_rotvec(w @ rv).as_matrix()
        Ga = Rotation.from_rotvec(rv).as_matrix()               # each anchor's own turn, for its shift
        shift = sum(wi * (centre(vggt, a) - Gi @ moved[a][1]) for wi, a, Gi in zip(w, common, Ga))
        Cf = Gf @ C + shift              # between anchors the camera still moves as SfM measured it
        Rf = R @ Gf.T
        out[f] = (Rf, -Rf @ Cf)
    return out


def keep_closed(best_closed, best_open):
    """Keep the closed loop or not, and why, from the best outline match of each path."""
    # outlines barely notice drift (a can looks the same from every side), so the closed loop stays
    # unless SfM's own path fits clearly better, which would mean VGGT was the one that was off
    if best_open - best_closed > LOOP_TOLERANCE + 1e-9:     # exactly the margin is still a tie
        return False, (f"the video prefers SfM's path as found (outline match {best_open:.0%} vs "
                       f"{best_closed:.0%} with the loop closed); closing undone")
    return True, (f"the video accepts the closed loop (outline match {best_closed:.0%} vs "
                  f"{best_open:.0%} with SfM's path as found)")


def colour_prefers(c_a, c_b, margin=COLOUR_MARGIN):
    """Which camera set makes the frames agree clearly better on the colours: 'a', 'b' or None."""
    if c_a is None or c_b is None:
        return None
    if c_a < c_b * (1 - margin):
        return "a"
    if c_b < c_a * (1 - margin):
        return "b"
    return None


def decide(disagree, best_sfm=None, best_vggt=None):
    """'sfm' or 'vggt', and why. The outline scores are only needed when they disagree."""
    if disagree is None:
        return "sfm", "too few frames in common to compare; keeping SfM"
    if disagree < AGREE_DEG:
        return "sfm", f"SfM and VGGT agree ({disagree:.1f} degrees); keeping SfM"
    gain = best_vggt - best_sfm
    if gain >= OVERRULE:          # VGGT must be clearly better; a small difference keeps SfM
        return "vggt", (f"SfM and VGGT disagree ({disagree:.0f} degrees); the video prefers VGGT "
                        f"(outline match {best_vggt:.0%} vs {best_sfm:.0%})")
    return "sfm", (f"SfM and VGGT disagree ({disagree:.0f} degrees), but VGGT is not clearly better "
                   f"(outline match {best_vggt:.0%} vs {best_sfm:.0%}); keeping SfM")
