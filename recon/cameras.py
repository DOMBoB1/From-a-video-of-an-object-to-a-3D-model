"""Step 3, the cameras: my SfM on the processor while the graphics card runs VGGT, then the jury picks.

When they disagree, the video decides later, once the guesses are fitted.
"""
import threading

import numpy as np

from . import cache
from .geometry import camera_ups
from .maskcheck import posed_frames
from .postprocess import canonical_transform, orbit_angles, orbit_coverage


def level_up(poses, fallback, min_spread_deg=25, log=print):
    """The world's up from how a phone is held: level, so every picture's right side is horizontal."""
    X = np.array([R[0] for R, _ in poses.values()])                # each camera's x axis
    _, sv, vt = np.linalg.svd(X, full_matrices=False)       # not centred: the axes are directions
    spread = np.degrees(np.arcsin(np.clip(sv[1] / max(sv[0], 1e-12), 0, 1)))
    if spread < min_spread_deg:
        return fallback          # under 25 degrees of turning the right sides are almost parallel and tell nothing
    up = vt[2]                   # the direction square to all the right sides
    if np.mean(camera_ups(poses) @ up) < 0:
        up = -up
    log(f"up direction from the level phone (cameras turned {spread:.0f} degrees around the object)")
    return up


def up_direction(poses):
    """The scene's up: the circle's axis, or for a short arc the pictures' average up."""
    coverage, _ = orbit_coverage(poses)
    if coverage >= 90:
        return canonical_transform(poses)[0][2]
    up = np.mean(camera_ups(poses), axis=0)
    return up / np.linalg.norm(up)


LOOP_CLOSED, AS_FOUND, SFM, VGGT = " (loop closed)", " (SfM as found)", " (SfM poses)", " (VGGT poses)"   # names of the camera sets


def video_choice(best, labels, jury_pending, colour=None):
    """The second jury: which camera set the video picks from the quick fits, and why."""
    from .jury import OVERRULE, colour_prefers, decide, keep_closed
    colour = colour or {}
    label, reasons = labels[0], []

    def by_colour(a, b):
        # outlines barely see drift or a turned round object, colours do; so close outlines let the colours decide
        if abs(best.get(a, 0.0) - best.get(b, 0.0)) >= OVERRULE:
            return None                          # the outlines tell them apart: they decide
        return colour_prefers(colour.get(a), colour.get(b))
    if AS_FOUND in labels:
        # first: does the video accept the closed loop, or is SfM's path as found better
        keep, why = keep_closed(best.get(label, 0.0), best.get(AS_FOUND, 0.0))
        says = by_colour(label, AS_FOUND)
        if says is not None and (says == "a") != keep:
            keep = says == "a"
            why = (f"the outlines barely differ ({best.get(label, 0.0):.0%} with the loop closed, "
                   f"{best.get(AS_FOUND, 0.0):.0%} as found), but the frames agree clearly better on the "
                   f"colours {'with the loop closed' if keep else 'with SfM path as found'} "
                   f"({colour[label]:.1f} vs {colour[AS_FOUND]:.1f}); closing {'kept' if keep else 'undone'}")
        reasons.append(why)
        if not keep:
            label = AS_FOUND
    if jury_pending is not None and VGGT in labels:
        # then, if SfM and VGGT disagreed, the video picks between them; this still matters after an undone
        # closing, which used only some of VGGT's frames (the lighter: 7 % closed, 64 % as found, 83 % VGGT)
        choice, why = decide(jury_pending, best.get(label, 0.0), best.get(VGGT, 0.0))
        says = by_colour(label, VGGT)
        if says is not None and (says == "b") != (choice == "vggt"):
            choice = "vggt" if says == "b" else "sfm"
            why = (f"SfM and VGGT disagree ({jury_pending:.0f} degrees) and their outlines barely differ "
                   f"({best.get(label, 0.0):.0%} vs {best.get(VGGT, 0.0):.0%} with VGGT), but the frames agree "
                   f"clearly better on the colours with {'VGGT' if choice == 'vggt' else 'SfM'} "
                   f"({colour[label]:.1f} SfM, {colour[VGGT]:.1f} VGGT)")
        reasons.append(why)
        if choice == "vggt":
            label = VGGT
    return label, reasons


MIN_FIT_FRAMES = 8        # frames with a camera and a mask needed to fit; with fewer, the best single view is used


def start_sfm(run):
    """Start my SfM in the background and return at once, so the graphics card can work meanwhile."""
    # SfM needs only the frames; a thread waits for its separate program and puts the answer in result
    result = {}
    image_size = (run.images[0].shape[1], run.images[0].shape[0])

    def work():
        try:
            result["poses"] = cache.get_poses(run.source, run.args, run.sfm_dir, len(run.images), run.log,
                                        image_size=image_size, key=run.key, reuse=run.args.reuse)
        except Exception as e:
            result["error"] = e
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread, result


class Cameras:
    """The cameras the run uses, and what the verdict needs to know about them."""

    def __init__(self, n_frames):
        self.poses = self.K = self.angles = self.table_points = None
        self.n_placed, self.coverage = 0, 0.0
        self.n_frames = n_frames                  # frames the chosen camera finder was given
        self.witness = self.jury_pending = None   # VGGT's answer; the disagreement left to the video
        self.as_found = None                      # cameras and table points before a loop closing

    def undo_loop(self):
        """Go back to SfM's path as found."""
        self.poses, self.table_points = self.as_found
        self.coverage = orbit_coverage(self.poses)[0]
        self.as_found = None

    def use_vggt(self):
        """Use VGGT's cameras instead."""
        w = self.witness
        self.poses, self.K, self.table_points = w[0], w[1], w[2].astype(float)
        self.n_placed, self.coverage, self.n_frames = len(w[0]), orbit_coverage(w[0])[0], len(w[0])


def choose_cameras(run, masks, sfm_thread, sfm_result):
    """The first jury: SfM's cameras, VGGT's, the loop closed if SfM drifted, or the question left to the video."""
    from .export import read_ply
    from .jury import AGREE_DEG, close_loop, decide, drift, drifts, rotation_disagreement
    cams = Cameras(len(run.images))
    log = run.log
    # VGGT on the GPU, while SfM is still running on the CPU
    cams.witness = cache.get_witness(run.images, run.vggt_dir, run.key, run.args.reuse, log)
    if sfm_thread.is_alive():
        log("waiting for SfM ...")
    sfm_thread.join()
    if "error" in sfm_result:
        raise sfm_result["error"]
    cams.poses, cams.K = sfm_result["poses"]
    if cams.poses is not None:
        cams.n_placed, cams.coverage = len(cams.poses), orbit_coverage(cams.poses)[0]
        if (run.sfm_dir / "points.ply").exists():
            cams.table_points = read_ply(run.sfm_dir / "points.ply")[0].astype(float)
        if len(posed_frames(cams.poses, masks)) < MIN_FIT_FRAMES:
            log(f"only {len(posed_frames(cams.poses, masks))} frames have a camera pose from SfM; not enough to fit")
            cams.poses = None
    if cams.witness is not None and cams.poses is not None and drifts(cams.poses, cams.witness[0]):
        # neighbours agree but far frames do not, so SfM drifted; VGGT's frames anchor a smooth correction,
        # and since the path is now in VGGT's space the table is looked for among VGGT's points
        near, far = drift(cams.poses, cams.witness[0])
        cams.as_found = cams.poses, cams.table_points   # the video checks the closing (fit_best)
        cams.poses = close_loop(cams.poses, cams.witness[0])
        cams.table_points = cams.witness[2].astype(float)
        cams.coverage = orbit_coverage(cams.poses)[0]
        log(f"SfM's path drifted along the orbit (vs VGGT: {near:.1f} degrees between neighbouring frames, "
            f"{far:.0f} between distant ones); loop closed with VGGT's frames as anchors; the video will check it")
    if cams.witness is not None:
        if cams.poses is None and len(posed_frames(cams.witness[0], masks)) >= MIN_FIT_FRAMES:
            log("jury: SfM gave no usable camera poses; using VGGT's")
            cams.use_vggt()
        elif cams.poses is not None:
            disagree = rotation_disagreement(cams.poses, cams.witness[0])
            if disagree is None or disagree < AGREE_DEG:
                log("jury: " + decide(disagree)[1] + (" (its path with the loop closed)" if cams.as_found else ""))
            else:
                cams.jury_pending = disagree        # the video decides once the guesses exist
                log(f"jury: SfM and VGGT disagree ({disagree:.0f} degrees); the video will decide")
    if cams.poses is None:
        log("no usable camera poses; using the best single view")
    else:
        log(f"{len(posed_frames(cams.poses, masks))} frames with camera pose and mask")
        cams.angles = orbit_angles(cams.poses)
    return cams


def pose_colours(run, masks, pose_sets, results, small):
    """For each camera set, how much the frames disagree on the best guess's colours; lower is better."""
    from .texture import colour_agreement
    out = {}
    for lab, p, Kp, _ in pose_sets:
        if not results.get(lab) or (lab, results[lab][0][1]) not in small:
            continue
        V, F = small[(lab, results[lab][0][1])]
        try:
            c = colour_agreement(V, F, run.images, p, Kp, masks)
        except Exception as e:                   # a check, never the reason a run fails
            run.sublog(f"   colour check{lab} failed: {e}")
            continue
        if c is not None:
            out[lab] = c
            run.log(f"colour check{lab}: the frames disagree by {c:.1f} on the model's colours")
    return out
