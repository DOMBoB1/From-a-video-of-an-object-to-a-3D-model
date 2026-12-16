"""The whole pipeline, from a phone video to a low-poly 3D model. Run as  python -m recon.generate videos/v7.mp4

The steps, in order: 1 frames, 2 masks, 3 cameras (my SfM and VGGT, with the jury), 4 shape guesses,
5 fit to the video, 6 table, 7 finish with size and colours, 8 the verdict.
The results go to outputs/models/<name>/; with --reuse, masks and cameras are kept in outputs/work/ for the next run.
"""
import argparse
import atexit
import shutil
import tempfile
import time
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import cache
from .cameras import AS_FOUND, VGGT, choose_cameras, level_up, pose_colours, start_sfm, up_direction, video_choice
from .export import export_model, export_textured, make_upright, save_coverage, zup_to_yup
from .frames import load_frames
from .guesses import finished, full_fit, guess_name, make_guesses, rival_guess
from .maskcheck import inconsistent_frames
from .postprocess import camera_elevation
from .quality import assess
from .gpu import gpu_busy_warning, gpu_memory_warning
from .refine import stand_on_table

ROOT = Path(__file__).resolve().parent.parent
VIDEOS = ROOT / "videos"                # the videos; the app saves its uploads in videos/uploads/
OUTPUTS = ROOT / "outputs"              # everything the pipeline makes
MODELS = OUTPUTS / "models"             # the finished models, one folder per video
WORK = OUTPUTS / "work"                 # saved work for runs with --reuse
DEFAULT_VIEWS = 3         # TripoSG guesses (--views)


def safe_name(path):
    """A folder name from a file name, for example v5 (2).mp4 gives v5_2."""
    # a name of only digits, like a phone's 1.MOV, gets its folder in front so two videos do not overwrite each other
    stem = Path(path).stem
    if stem.startswith(".") or not stem:
        stem = "video"
    elif stem.isdigit() and Path(path).parent.name:
        stem = f"{Path(path).parent.name}_{stem}"
    for a, b in ((" ", "_"), ("(", ""), (")", "")):
        stem = stem.replace(a, b)
    return stem.strip("_") or "video"


def result_name(base, object_rank=1):
    """A result's name: v7, or v7_object2 for the second biggest object."""
    return base if object_rank == 1 else f"{base}_object{object_rank}"


def real_scale(args, model, images, poses, K, masks=None, log=print):
    """Millimetres per model unit and how it was found, or None and None."""
    # a size given wins, then the label volume, then the marker sheet, then a rough guess from the filming distance
    from . import measure
    marker = None
    if poses:
        try:
            marker = measure.marker_scale(images, poses, K, args.marker_mm, log=log)
        except Exception as e:                   # the size is extra, so the model is never lost for it
            log(f"   marker search failed ({e}); no size from markers")
    found = measure.given_scale(model, args.height_mm, args.width_mm, args.volume_ml)
    if found is None and marker is None:
        found = measure.distance_guess(model, masks, K)
        if found is not None:
            log(f"   no reference: size {found[1]}")
    if found is None:
        return marker if marker is not None else (None, None)
    if marker is not None:                       # the markers' size is shown next to the one used, as a check
        size = " x ".join(f"{e * marker[0]:.0f}" for e in model.extents)
        log(f"   the markers say {size} mm ({(marker[0] / found[0] - 1):+.0%} vs the size used)")
    return found


def parse_args(argv=None):
    """The command line options."""
    p = argparse.ArgumentParser(description="Video -> clean, complete, low-poly 3D model (TripoSG + fit to video).")
    p.add_argument("input", help="video or image folder")
    p.add_argument("--reuse", action="store_true",
                   help="development: keep masks and camera poses in outputs/work/ and reuse them when the same "
                        "video is run again with the same frame settings")
    p.add_argument("--step", type=int, default=5,
                   help="keep one frame per STEP video frames at least; STEP is raised automatically "
                        "so that --max-frames frames cover the whole video")
    p.add_argument("--max-frames", type=int, default=80)
    p.add_argument("--max-width", type=int, default=1280)
    p.add_argument("--views", type=int, default=DEFAULT_VIEWS, help="number of guesses (one per frame) to fit and compare")
    p.add_argument("--faces", type=int, default=6000, help="triangles in the final low-poly model")
    p.add_argument("--no-texture", action="store_true",
                   help="no colours: skip projecting the video onto the model (<name>_textured.*)")
    p.add_argument("--height-mm", type=float, help="real height of the object; the model is scaled to mm")
    p.add_argument("--width-mm", type=float,
                   help="real width of the object (largest horizontal size, e.g. a can's diameter: 66 mm "
                        "for most 330/500 ml cans); the model is scaled to mm")
    p.add_argument("--object", type=int, default=1,
                   help="with several objects in view: which one to model, by size (1 = biggest); results "
                        "go to <name>_object<N>")
    p.add_argument("--glass", action="store_true",
                   help="glass or clear plastic: the coloured model is see-through in viewers (GLB, OBJ)")
    p.add_argument("--volume-ml", type=float,
                   help="volume on the label of a closed container (e.g. 500 for a 500 ml can); the model "
                        "is scaled so that it holds that much")
    p.add_argument("--marker-mm", type=float, default=40.0,
                   help="side of the printed markers (python -m recon.measure --sheet sheet.pdf), found "
                        "automatically in the video for the real size (default 40)")
    from . import gpu
    gpu.add_arguments(p)
    return p.parse_args(argv)


class Run:
    """What every step of one run needs: the options, the frames, where files go, the log and the warnings."""

    def __init__(self, args):
        from . import gpu
        self.args = args
        self.t_start = time.time()
        gpu.cap_memory(args.max_gpu_gb)
        self.source = Path(args.input)
        self.base = safe_name(self.source)
        self.name = result_name(self.base, args.object)
        frames = load_frames(self.source, args.step, args.max_frames, args.max_width)
        if len(frames) < 2:
            raise SystemExit(f"need at least 2 frames, found {len(frames)} in {self.source}")
        self.images = [f.image for f in frames]
        self.key = cache.cache_key(self.source, frames)
        if args.reuse:
            self.out = WORK / f"{self.base}_gen"
        else:                                       # a normal run keeps only the results folder
            self.out = Path(tempfile.mkdtemp(prefix=f"recon_{self.name}_"))
            atexit.register(shutil.rmtree, self.out, True)
        self.out.mkdir(parents=True, exist_ok=True)  # only once the input is known to be readable
        self.sfm_dir = WORK / self.base if args.reuse else self.out / "sfm"
        self.vggt_dir = WORK / f"{self.base}_vggt" if args.reuse else self.out / "vggt"
        self.results = MODELS / self.name
        self.results.mkdir(parents=True, exist_ok=True)
        self.warnings = []
        self.log(f"{len(self.images)} frames of {self.images[0].shape[1]}x{self.images[0].shape[0]} "
                 f"(from {frames[0].name} to {frames[-1].name})")
        self.warn_gpu(busy=True)                 # before this run's models use it

    def log(self, msg):
        """Print a line with the seconds since the start."""
        print(f"[{time.time() - self.t_start:6.0f}s] {msg}", flush=True)

    def sublog(self, msg):
        """A log line indented under the one before."""
        self.log("   " + msg)

    def warn_gpu(self, busy=False):
        """Warn if other programs took the card's memory, or with busy, keep it busy."""
        for w in (gpu_memory_warning(), gpu_busy_warning() if busy else None):
            if w:
                self.warn(w)

    def warn(self, w):
        """Log a warning and keep it for the verdict."""
        self.log(w)
        if w not in self.warnings:
            self.warnings.append(w)


def get_masks(run):
    """Step 2: the object's mask in every frame, without the ones that suddenly change shape, and those left out."""
    args, out, images = run.args, run.out, run.images
    tag = result_name("masks", args.object)
    saved = out / f"{tag}.npz"
    key_file = out / f"{tag}_key.txt"
    masks = None
    if saved.exists() and args.reuse:
        masks = cache.load_masks(saved, key_file, run.key, images[0].shape[:2], run.log)
    if masks is None:
        from .segment import sam2_masks
        info = {}
        masks = dict(enumerate(sam2_masks(images, log=run.log, rank=args.object, info=info)))
        if info.get("objects", 1) > 1 and args.object == 1:
            run.warnings.append(f"warning: {info['objects']} objects in view; the biggest was modelled "
                                f"(--object 2 for the next one, or film one object at a time)")
        cache.save_masks(saved, key_file, masks, run.key)
    dropped = set(inconsistent_frames(masks, log=run.log))
    return {f: m for f, m in masks.items() if f not in dropped}, dropped


@dataclass
class Best:
    """The chosen guess."""
    guess: object          # its frame number, or HUNYUAN
    mesh: object           # fitted to the video (or as the network made it)
    fit: dict | None       # what the fit measured; None: not fitted to the video
    image: object          # the picture it was made from


def _unfitted(r, g):
    """With no cameras to fit with: the first guess as the network made it."""
    i, mesh, image = g.list[0]
    r.best, r.final, r.up = Best(i, mesh, None, image), mesh, np.array([0.0, 1.0, 0.0])
    return r


def fit_best(run, masks, cams, g):
    """Step 5: the quick fits pick the best guess (and the cameras if the jury is still out), then it gets the full fit."""
    log = run.log
    r = types.SimpleNamespace(best=None, rival=None, final=None, up=None, lvl=None, net_up=None)
    if cams.poses is None:
        return _unfitted(r, g)
    label, scored, placed = rank_guesses(run, masks, cams, g)
    if g.pool is not None:
        g.pool.shutdown()
    r.rival = rival_guess(scored, placed)
    if r.rival is not None:
        log(f"the guesses from {guess_name(scored[0][1])} and {guess_name(r.rival[0])} fit the video about "
            f"equally ({scored[0][0]:.0%} and {r.rival[1]:.0%}) but differ in shape "
            f"({r.rival[2]:.0%} of the surface); the video does not show which is right")
    if scored:
        r.best = fit_leader(run, masks, cams, g, label, scored[0])
    if g.early is not None:
        g.early.stop()
    if r.best is None:
        return _unfitted(r, g)
    info = r.best.fit
    log(f"best: guess from {guess_name(r.best.guess)}, outline match {info['iou_good']:.0%} "
        f"on the frames that agree ({len(info['bad_frames'])} left out)")
    r.final = r.best.mesh
    fix_bad_frames(run, masks, cams, r.best)
    mu = info.get("mesh_up_world")
    r.net_up = mu / np.linalg.norm(mu) if mu is not None else None
    r.lvl = level_up(cams.poses, fallback=None, log=log)
    # up from the level phone first, then the network's up, then the circle's axis
    r.up = r.lvl if r.lvl is not None else (r.net_up if r.net_up is not None else up_direction(cams.poses))
    return r


def rank_guesses(run, masks, cams, g):
    """Read the quick fits: the camera set the video picks, the guesses best first, and points on each."""
    log = run.log
    placed = {}                                  # points on each placed guess, per camera set
    small = {}                                   # the placed small copy of each guess, per camera set

    def quick_fits(label=""):
        """Results of the quick fits for one set of poses, best first."""
        out = []
        failed = lambda i, e: log(f"   quick fit of {guess_name(i)}{label} failed: {e}")   # noqa: E731
        for _, i, mesh, image, (score, points, copy) in finished(g.futures, label=label, on_error=failed):
            placed[(label, i)], small[(label, i)] = points, copy
            log(f"quick fit, guess from {guess_name(i)}{label}: outline match {score:.0%}")
            out.append((score, i, mesh, image))
        return sorted(out, key=lambda x: -x[0])

    label = ""
    labels = [s[0] for s in g.pose_sets]
    if len(labels) > 1:                          # the same guesses fitted with each camera set: the second jury
        results = {lab: quick_fits(lab) for lab in labels}
        colour = pose_colours(run, masks, g.pose_sets, results, small)
        label, reasons = video_choice({lab: res[0][0] for lab, res in results.items() if res}, labels,
                                      cams.jury_pending, colour)
        for why in reasons:
            log("jury: " + why)
        if label == VGGT:
            cams.use_vggt()
        elif label == AS_FOUND:
            cams.undo_loop()
        cams.as_found = None
        scored = results[label]
    elif len(g.list) > 1:
        scored = quick_fits()
    else:
        scored = [(0.0, *g.list[0])]
    return label, scored, {i: pts for (lab, i), pts in placed.items() if lab == label}


def fit_leader(run, masks, cams, g, label, leader):
    """The full fit of the leading guess, taken from the early fit if that one fitted it; None if it failed."""
    _, i, mesh, image = leader
    run.log(f"full fit of the guess from {guess_name(i)} (CPU) ...")
    try:
        early = g.early.take(label, i) if g.early is not None else None
        if early is not None:
            fitted, info, lines = early
            for line in lines:
                run.sublog(line)
            run.sublog("(fitted while Hunyuan3D-2mv ran)")
        else:
            fitted, info = full_fit(mesh, cams.poses, cams.K, masks, up_direction(cams.poses),
                                    run.args.faces, run.sublog)
        return Best(i, fitted, info, image)
    except Exception as e:
        run.log(f"   fit failed: {e}")
        return None


def fix_bad_frames(run, masks, cams, best):
    """Correct the few cameras that disagree with the fitted model; the ones that cannot be corrected stay out."""
    info, poses = best.fit, cams.poses
    bad = set(info.get("bad_frames", []))
    if not bad or len(bad) >= len(poses) // 2:
        return                                   # half or more disagreeing means the fit is wrong, not the cameras
    from .fit import refine_bad_frames
    fixed = refine_bad_frames(best.mesh, poses, cams.K, masks, bad, info["iou_good"], log=run.sublog)
    cams.poses = {f: fixed.get(f, p) for f, p in poses.items() if f not in bad or f in fixed}
    info["bad_frames"] = sorted(bad - set(fixed))
    info["fixed_frames"] = sorted(fixed)


def finish(run, cams, r, stood, dropped, masks):
    """Steps 7 and 8: upright, low-poly, real size, colours, the verdict, and all the files written."""
    from .preview import save_preview
    args, log, name, results = run.args, run.log, run.name, run.results
    best, final, up = r.best, stood.mesh, stood.up
    # how high the phone was held (for the verdict), measured before the model is moved
    elevation = None
    if best.fit is not None:
        elevation = camera_elevation(cams.poses, final.bounding_box.centroid, up / np.linalg.norm(up))
    upright = make_upright(final, up)            # the same points as the fitted model, only turned, so colours map back
    model, checks = low_poly(run, upright)
    # the placed share counts against the frames the chosen camera finder was given, since VGGT sees only 32
    verdict, problems = assess(cams.n_frames, cams.n_placed, cams.coverage,
                               len(dropped) * cams.n_frames / len(run.images), best.fit, elevation,
                               rival=r.rival is not None)
    problems += [w.removeprefix("warning: ") for w in run.warnings]   # warnings are listed but do not change the verdict
    mm, how = real_scale(args, model, run.images, cams.poses if best.fit is not None else None, cams.K,
                         masks, log=run.sublog)
    extents = export_model(model, results / name, ("obj", "stl"), mm)   # STL always, for the slicer
    colours = face_seen = None
    if not args.no_texture and best.fit is not None:
        colours, face_seen = write_colours(run, cams, masks, model, upright, stood.seen, mm)
    fit_text = f", outline match {best.fit['iou_good']:.0%}" if best.fit else ", not fitted to the video"
    save_preview(zup_to_yup(model), results / f"{name}.png", image=best.image,
                 title=f"{name}: {verdict}{fit_text}", face_colors=colours)
    if face_seen is not None:                    # which parts the video showed and which are guessed
        save_coverage(model, face_seen, results / f"{name}_coverage.png", best.image, name, log)
    from .measure import size_text
    ml = model.volume * mm ** 3 / 1000 if mm and model.is_watertight else None
    size = size_text(extents, ml, how if mm else None)
    (results / f"{name}_size.txt").write_text(size + "\n", encoding="utf-8")
    log(f"done: {len(model.faces)} triangles, closed={checks['watertight']}, size {size}")
    log(f"model: {results / (name + '.obj')}   preview: {results / (name + '.png')}")
    log(f"quality: {verdict}" + ("" if problems else " (nothing to improve found)"))
    for problem in problems:
        log(f"   - {problem}")


def low_poly(run, model):
    """The model reduced to --faces triangles without smoothing, standing at zero, and its checks."""
    import trimesh
    from .meshclean import reduce_keep_detail
    v, f, checks = reduce_keep_detail(np.asarray(model.vertices), np.asarray(model.faces),
                                      target_faces=run.args.faces, log=run.sublog)
    model = trimesh.Trimesh(v, f, process=False)
    model.vertices[:, 2] -= model.vertices[:, 2].min()
    return model, checks


def write_colours(run, cams, masks, model, upright, seen, mm):
    """Put the video's colours on the model and save _textured.glb and .obj; gives the colours and what was seen."""
    from . import texture
    args, log, name, results = run.args, run.log, run.name, run.results
    F = np.asarray(model.faces)
    world = texture.to_world(seen.vertices, upright.vertices, np.asarray(model.vertices))
    baked = {}
    tex, flat, _ = texture.bake(world, F, run.images, cams.poses, cams.K, masks, log=run.sublog, info=baked)
    glb = export_textured(texture.textured_mesh(np.asarray(model.vertices), F, flat, tex),
                          results / name, ("obj",), mm or 1.0, glass=args.glass)
    log(f"colours: {glb}")
    return texture.face_colours(flat, tex), baked.get("face_seen")


def main(argv=None):
    """Run every step in order."""
    run = Run(parse_args(argv))                      # 1, the frames are read here
    sfm_thread, sfm_result = start_sfm(run)          # 3 starts first: my SfM in another program on the processor
    from .segment import NoObjectOnSheet
    try:
        masks, dropped = get_masks(run)              # 2 on the graphics card meanwhile
    except NoObjectOnSheet as e:
        run.log(str(e))
        raise SystemExit(1)
    cams = choose_cameras(run, masks, sfm_thread, sfm_result)    # VGGT, then the first jury
    guesses = make_guesses(run, masks, cams)        # 4, quick fits running alongside
    r = fit_best(run, masks, cams, guesses)         # 5, with the second jury
    finish(run, cams, r, stand_on_table(run, cams, r, masks), dropped, masks)   # 6, then 7 and 8


if __name__ == "__main__":
    main()
