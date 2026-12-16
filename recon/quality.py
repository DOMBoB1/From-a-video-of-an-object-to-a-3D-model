"""The verdict: how much to trust the model, and what to film differently next time.

These limits only choose the words of the report; they change nothing in the model.
"""

MIN_COVERAGE = 270        # degrees of the circle around the object seen by placed cameras
MIN_PLACED = 0.6          # share of frames with a camera pose
MAX_BAD_MASKS = 0.15      # share of frames whose outline was unreliable
MAX_BAD_POSES = 0.15      # share of placed frames that disagree with the others
MIN_MATCH = 0.85          # outline overlap on the frames that agree
MAX_SOLIDITY_GAP = 0.05   # the model's outline more or less hollow than the object's
ELEVATION = (15, 65)      # degrees above the object; 30 to 45 shows the top and the sides


def assess(n_frames, n_placed=0, coverage=0.0, bad_masks=0, fit=None, elevation=None, rival=False):
    """good, usable or poor, and the problems found, each with what to change."""
    problems, serious = [], 0
    if fit is None:
        problems.append("no camera positions could be used, so the shape is a guess from one picture; "
                        "film slower, all the way round, with the object on a patterned surface")
        return "poor", problems
    placed = n_placed / max(n_frames, 1)
    if placed < MIN_PLACED:
        serious += 1
        problems.append(f"the camera position was found for only {placed:.0%} of the frames; "
                        "move slower, use more light, put the object on a patterned surface")
    if coverage < MIN_COVERAGE:
        serious += coverage < 180                # under half the circle is serious
        problems.append(f"the cameras saw only {coverage:.0f} of 360 degrees around the object; "
                        "the unseen side is guessed - film all the way round")
    if bad_masks > MAX_BAD_MASKS * n_frames:
        problems.append(f"the object's outline was unreliable in {bad_masks} frames; keep hands and other "
                        "things away from it and keep it whole in the picture")
    bad_poses = len(fit.get("bad_frames", []))
    if bad_poses > MAX_BAD_POSES * max(n_placed, 1):
        problems.append(f"{bad_poses} camera positions disagree with the rest (usually fast or "
                        "shaky movement); move slower and steadier")
    if elevation is not None and elevation < ELEVATION[0]:
        problems.append(f"filmed from only {elevation:.0f} degrees above the object, so the top is barely "
                        "seen; hold the phone higher, about 30-45 degrees, looking down at it")
    elif elevation is not None and elevation > ELEVATION[1]:
        problems.append(f"filmed from {elevation:.0f} degrees above, almost straight down, so the sides "
                        "are barely seen; lower the phone to about 30-45 degrees")
    match = fit.get("iou_good", 0.0)
    if match < MIN_MATCH:
        serious += 1
        problems.append(f"the model's outline matches the video only {match:.0%}; the shape may be off")
    gap = fit.get("solidity_gap", 0.0)
    if abs(gap) > MAX_SOLIDITY_GAP:
        problems.append("the model's outline is " + ("less" if gap > 0 else "more")
                        + " hollow than the object's (a handle, gap or opening may be missing or invented)")
    if rival:
        problems.append("two shape guesses fit the video equally well but differ (a handle, the back or the "
                        "top), so the video does not show which is right; film the part that was not seen")
    verdict = "poor" if serious else ("usable" if problems else "good")     # poor only for serious problems
    return verdict, problems
