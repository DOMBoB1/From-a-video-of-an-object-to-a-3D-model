"""Find frames whose mask suddenly changes shape compared with its neighbours, and leave them out.

The outline changes smoothly as the camera moves, so a sudden change means a hand cut it,
it merged with something, or it lost part of the object.
"""
import cv2
import numpy as np

FLOOR = {"solidity": 0.03, "circularity": 0.03, "elongation": 0.05, "log_area": 0.15}   # smallest spread allowed per number
WINDOW = 3          # neighbours on each side
Z_LIMIT = 4.0       # a change this many times bigger than usual counts as sudden
MAX_DROP = 0.25     # never drop more than this share of the frames


def posed_frames(poses, masks, at_most=None):
    """Frames with a camera pose and a mask, in order, at most at_most of them spread evenly."""
    frames = sorted(f for f in poses if f in masks and masks[f].any())
    if at_most is not None and len(frames) > at_most:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, at_most).round().astype(int)]
    return frames


def border_share(mask):
    """How much of the picture's four edges the mask covers, from 0 to 4."""
    return mask[0].mean() + mask[-1].mean() + mask[:, 0].mean() + mask[:, -1].mean()


def describe(mask):
    """Shape numbers of one mask that do not depend on its place, size or turn; None if empty."""
    m = mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero(areas >= 0.05 * areas.max())
    # all real pieces together: an object can be two pieces (a pair of shoes, a handle
    # whose joint is hidden); describing only the largest would jump when they part
    main = np.isin(labels, keep).astype(np.uint8)
    contours, _ = cv2.findContours(main, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    area = float(sum(cv2.contourArea(c) for c in contours))
    if area < 20:
        return None
    pts = np.vstack(contours)
    hull = float(cv2.contourArea(cv2.convexHull(pts)))
    perim = float(sum(cv2.arcLength(c, True) for c in contours))
    (_, _), (w, h), _ = cv2.minAreaRect(pts)
    H, W = m.shape
    return {
        "solidity": area / max(hull, 1e-9),                          # drops with a handle or a gap
        "circularity": 4 * np.pi * area / max(perim ** 2, 1e-9),     # roundness, drops with ragged edges
        "elongation": min(w, h) / max(w, h, 1e-9),                   # short side over long side of the box
        "log_area": float(np.log(m.sum())),                          # size, changes slowly as the camera moves
        "pieces": len(keep),                                         # blobs of at least 5 % of the largest
        # cut by the picture's edge: its outline changes for a real reason (the object
        # is leaving the picture), not because the mask is wrong
        "at_border": bool(main[:2].any() or main[-2:].any() or main[:, :2].any() or main[:, -2:].any()),
    }


def inconsistent_frames(masks, log=print):
    """Frames (keys of `masks`) whose mask disagrees with its neighbours, worst first."""
    frames = sorted(masks)
    desc = {f: describe(masks[f]) for f in frames}
    bad = {f: np.inf for f in frames if desc[f] is None}           # empty mask
    good = [f for f in frames if desc[f] is not None]
    if len(good) < 2 * WINDOW + 1:
        return sorted(bad, key=lambda f: -bad[f])

    keys = list(FLOOR)
    vals = np.array([[desc[f][k] for k in keys] for f in good])
    pieces = np.array([desc[f]["pieces"] for f in good])
    diffs = np.zeros_like(vals)
    for i in range(len(good)):
        nb = [j for j in range(max(0, i - WINDOW), min(len(good), i + WINDOW + 1)) if j != i]
        diffs[i] = vals[i] - np.median(vals[nb], axis=0)       # compared with the median of its neighbours
    # how much a frame normally differs from its neighbours in this video (MAD), so a video whose
    # outline changes a lot, like a flat object seen edge on and then from the top, is not punished
    spread = 1.4826 * np.median(np.abs(diffs), axis=0)
    spread = np.maximum(spread, [FLOOR[k] for k in keys])
    z = np.abs(diffs) / spread
    score = z.max(axis=1)
    usual_pieces = np.median(pieces)
    reason = {f: "empty" for f in bad}
    for i, f in enumerate(good):
        if desc[f]["at_border"]:
            continue
        extra = pieces[i] > usual_pieces
        if score[i] > Z_LIMIT or (extra and score[i] > Z_LIMIT / 2):     # an extra piece needs less proof
            bad[f] = float(score[i])
            reason[f] = keys[int(np.argmax(z[i]))].replace("_", " ") + (", extra piece" if extra else "")
    ranked = sorted(bad, key=lambda f: -bad[f])
    limit = int(MAX_DROP * len(frames))
    if len(ranked) > limit:
        log(f"   {len(ranked)} masks look unusual; the outline changes a lot in this video, "
            f"leaving out only the {limit} most unusual")
        ranked = ranked[:limit]
    for f in sorted(ranked):
        log(f"   mask of frame {f} differs from its neighbours ({reason[f]}); left out")
    return ranked
