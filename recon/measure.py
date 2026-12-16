"""The real size: how many millimetres one unit of the model is.

A small object filmed close looks the same as a big one filmed far, so the size comes from something known:
the marker sheet, the label's volume, a ruler, or else a rough guess from a usual filming distance.
Depth networks that guess size were 40 to 110 % off on 11 test videos, so they are not used.
"""
import argparse

import cv2
import numpy as np

MARKER_MM = 40.0                     # printed side of each marker
SHEET_MM = (210.0, 297.0)            # A4 portrait
# where the 4 markers' centres are on the sheet, in mm from the top left corner
SHEET_CENTRES = {0: (30.0, 30.0), 1: (180.0, 30.0), 2: (30.0, 267.0), 3: (180.0, 267.0)}
DICTIONARY = cv2.aruco.DICT_4X4_50
MAX_REPROJ_PX = 3.0                  # a corner seen farther off than this, or 3 times the usual error, is dropped
MIN_VIEWS = 3                        # frames that must see a corner to place it in 3D
MAX_SPREAD = 0.05                    # the distances may disagree this much (median deviation)


def _detector():
    """The ArUco marker finder, with corners found to a fraction of a pixel."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTIONARY), params)


def detect_markers(image, det=None):
    """The corners and numbers of the markers in one picture."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return (det or _detector()).detectMarkers(gray)[:2]


def find_markers(images, frames):
    """Every marker corner and where it is in each frame that sees it."""
    det = _detector()
    seen = {}
    for f in frames:
        corners, ids = detect_markers(images[f], det)
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel()):
            for k in range(4):
                seen.setdefault((int(i), k), {})[f] = c[0, k].astype(float)
    return seen


def _triangulate(obs, poses, K):
    """A corner's 3D point from the frames that see it, solved again without the ones that do not fit, or None."""
    views = {f: xy for f, xy in obs.items() if f in poses}
    for _ in range(2):
        if len(views) < MIN_VIEWS:
            return None
        rows = []
        for f, (x, y) in views.items():
            P = K @ np.column_stack(poses[f])
            rows += [x * P[2] - P[0], y * P[2] - P[1]]
        X = np.linalg.svd(np.array(rows))[2][-1]
        if abs(X[3]) < 1e-12:
            return None
        X = X[:3] / X[3]
        err = {}
        for f, xy in views.items():
            R, t = poses[f]
            p = R @ X + t
            if p[2] <= 0:
                err[f] = np.inf
                continue
            q = K @ p
            err[f] = np.hypot(*(q[:2] / q[2] - xy))
        # frames far off the rest have a wrong detection or camera; the limit grows with the usual error
        gate = max(MAX_REPROJ_PX, 3 * float(np.median([e for e in err.values() if np.isfinite(e)] or [np.inf])))
        good = {f: views[f] for f, e in err.items() if e <= gate}
        if len(good) == len(views):
            return X
        views = good
    return X if len(views) >= MIN_VIEWS else None


def marker_scale(images, poses, K, marker_mm=MARKER_MM, log=print):
    """Millimetres per model unit from the marker sheet, and how, or None."""
    # the markers' 40 mm sides and the 150 and 237 mm between them; the long ones make it precise
    seen = find_markers(images, sorted(poses))
    if not seen:
        return None
    pts = {key: _triangulate(obs, poses, K) for key, obs in seen.items()}
    pts = {k: X for k, X in pts.items() if X is not None}
    # at least 2 of the sheet's markers: a pattern can look like one marker (it happened on a can's label),
    # but not like two at the right distance
    ids = sorted({i for i, k in pts if i in SHEET_CENTRES and all((i, c) in pts for c in range(4))})
    if len(ids) < 2:
        log(f"   markers seen ({len({i for i, _ in seen})}), but not 2 of the sheet's placed in 3D "
            f"(each in {MIN_VIEWS}+ frames); no size from markers")
        return None
    measured, true = [], []
    for i in ids:
        for c in range(4):
            measured.append(np.linalg.norm(pts[(i, c)] - pts[(i, (c + 1) % 4)]))
            true.append(marker_mm)
    centre = {i: np.mean([pts[(i, c)] for c in range(4)], axis=0) for i in ids}
    on_sheet = [i for i in ids if i in SHEET_CENTRES]
    k = marker_mm / MARKER_MM                     # if printed smaller or larger, the whole sheet is
    for x, a in enumerate(on_sheet):
        for b in on_sheet[x + 1:]:
            measured.append(np.linalg.norm(centre[a] - centre[b]))
            true.append(k * np.hypot(*np.subtract(SHEET_CENTRES[a], SHEET_CENTRES[b])))
    m, t = np.array(measured), np.array(true)
    scale = float(t @ m / (m @ m))                # least squares, so the long distances weigh most
    spread = float(np.median(np.abs(scale * m / t - 1)))
    frames = len({f for obs in seen.values() for f in obs})
    if spread > MAX_SPREAD:
        log(f"   markers found but their distances disagree by {spread:.0%} (camera poses or "
            f"marker size off); not used")
        return None
    return scale, (f"{len(ids)} printed marker{'s' if len(ids) > 1 else ''} seen in {frames} frames "
                   f"({len(m)} known distances, agree within {spread:.1%})")


def volume_scale(mesh, ml):
    """Millimetres per unit so the closed model holds the label's volume."""
    # only for closed containers filled to the brim, like cans; a cup's label volume is not its outside
    vol = abs(mesh.volume) if mesh.is_watertight else mesh.convex_hull.volume
    how = f"label volume {ml:g} ml" + ("" if mesh.is_watertight else " (model not closed: outer hull used)")
    return float(np.cbrt(ml * 1000.0 / vol)), how     # cube root, because volume grows with the size cubed


def given_scale(model_zup, height_mm=None, width_mm=None, volume_ml=None):
    """Millimetres per unit from a size the user gives, or None; height first, then width, then volume."""
    if height_mm:
        return height_mm / model_zup.extents[2], f"height {height_mm:g} mm given"
    if width_mm:
        return width_mm / max(model_zup.extents[0], model_zup.extents[1]), f"width {width_mm:g} mm given"
    if volume_ml:
        return volume_scale(model_zup, volume_ml)
    return None


TYPICAL_DISTANCE_MM = 240.0        # the median real filming distance of 10 videos of known size (17 to 63 cm)
GUESSED = "guessed"                # in the size line: the app tells a guess by this word


def distance_guess(model_zup, masks, K):
    """A rough size from a usual filming distance, labelled guessed, or None."""
    # the object's longest side in pixels, times the distance, over the focal length; median error 23 %
    if K is None or not masks:
        return None
    longs = []
    for m in masks.values():
        m = np.asarray(m).astype(np.uint8)
        if m.sum() < 500 or m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        longs.append(max(cv2.minAreaRect(max(cnts, key=cv2.contourArea))[1]))
    if not longs or max(model_zup.extents) <= 0:
        return None
    longest_mm = float(np.median(longs)) * TYPICAL_DISTANCE_MM / float(K[0][0])
    return (longest_mm / max(model_zup.extents),
            f"{GUESSED} from a typical filming distance: about +-25 %, measure it for an accurate print")


NO_SIZE = ("(no real size: measure the object with a ruler and run "
           "python -m recon.rescale outputs/models/<name> --height-mm H, or film it on the marker sheet)")


def size_text(extents, ml=None, how=None):
    """The line saved in _size.txt."""
    if how is None:
        return " x ".join(f"{e:.2f}" for e in extents) + " " + NO_SIZE
    volume = f", {ml:.0f} ml" if ml is not None else ""
    about = "about " if how.startswith(GUESSED) else ""
    return f"{about}{extents[0]:.0f} x {extents[1]:.0f} mm, {extents[2]:.0f} mm high{volume} ({'' if about else 'from '}{how})"


# where make_sheet prints something, in mm: the markers, the 100 mm bar and its text;
# segment.py keeps all of it out of the object's mask
SHEET_PRINT_MM = ([(cx - 23, cy - 23, cx + 23, cy + 23) for cx, cy in SHEET_CENTRES.values()]
                  + [(52, 82, 158, 94), (9, 96, 201, 120)])


def make_sheet(path, marker_mm=MARKER_MM, dpi=300):
    """The A4 marker sheet, with a 100 mm bar to check the printer kept the size."""
    from PIL import Image
    px = lambda mm: int(round(mm / 25.4 * dpi))                      # noqa: E731
    W, H = px(SHEET_MM[0]), px(SHEET_MM[1])
    page = np.full((H, W), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(DICTIONARY)
    s = px(marker_mm)
    for i, (cx, cy) in SHEET_CENTRES.items():
        m = cv2.aruco.generateImageMarker(d, i, s)
        x0, y0 = px(cx) - s // 2, px(cy) - s // 2
        page[y0:y0 + s, x0:x0 + s] = m
    y = px(SHEET_MM[1] / 2 - 60)
    x0, x1 = px(55), px(155)
    cv2.rectangle(page, (x0, y), (x1, y + px(3)), 0, -1)
    for xm in range(0, 101, 10):
        x = px(55 + xm)
        cv2.line(page, (x, y - px(4 if xm % 50 == 0 else 2)), (x, y), 0, max(1, px(0.4)))
    lines = ["This bar must be 100 mm. Print at 100 % (actual size), not 'fit to page'.",
             "If it is not 100 mm, measure it and give: --marker-mm 40 x (your mm) / 100",
             "Put the object in the middle; film all around it; keep the markers in view."]
    for n, text in enumerate(lines):
        cv2.putText(page, text, (px(12), y + px(14 + 7 * n)), cv2.FONT_HERSHEY_SIMPLEX, dpi / 300 * 0.95,
                    0, max(1, dpi // 150), cv2.LINE_AA)
    Image.init()                                 # loads every format, the PDF writer needs it
    Image.fromarray(page).convert("1").save(path, resolution=dpi)      # black and white, lossless
    return path


def main(argv=None):
    """The command line that makes the sheet."""
    p = argparse.ArgumentParser(description="Printable marker sheet for real size (A4).")
    p.add_argument("--sheet", default="marker_sheet.pdf", help="output file (.pdf or .png)")
    p.add_argument("--marker-mm", type=float, default=MARKER_MM)
    args = p.parse_args(argv)
    print(f"saved {make_sheet(args.sheet, args.marker_mm)}: print it at 100 % (actual size) on A4")


if __name__ == "__main__":
    main()
