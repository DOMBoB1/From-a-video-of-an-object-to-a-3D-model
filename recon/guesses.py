"""Step 4, the shape guesses: TripoSG from the best frames, maybe Hunyuan3D-2mv, each one quick fitted.

The quick fits run in worker processes on the processor while the graphics card makes the next guess.
"""
import os
import threading
import types

import numpy as np

from .cameras import AS_FOUND, LOOP_CLOSED, SFM, VGGT, up_direction, video_choice
from . import hunyuan
from .frames import pick_frames
from .hunyuan import HUNYUAN_NEED_GB
from .postprocess import look_at_point
from .gpu import CLOSE_GPU_APPS, free_gpu, gpu_memory_warning
from .triposg import generate, load_pipeline, object_image

_QUICK = {}              # what each worker process keeps: the masks
HUNYUAN = "H"            # the Hunyuan3D-2mv guess's name; TripoSG guesses use their frame number


def guess_name(i):
    """A guess's name for the log."""
    return "Hunyuan3D-2mv" if i == HUNYUAN else f"frame {i}"


def _quick_init(masks):
    """Runs when a worker starts: the masks are sent once, not with every job."""
    _QUICK["masks"] = masks


def _quick_job(mesh, poses, K, up):
    """Quick fit of one guess in a worker: its outline match, points on it, and a small placed copy."""
    from .fit import fit_mesh
    _, q = fit_mesh(mesh, poses, K, _QUICK["masks"], quick=True, up=up, log=lambda *_: None)
    return q["iou_mean"], q["points"], q["placed"]


def full_fit(mesh, poses, K, masks, up, faces, log):
    """The full fit of one guess: the fitted mesh and what the fit found."""
    from .fit import fit_mesh
    return fit_mesh(mesh, poses, K, masks, up=up, score_faces=faces, log=log)


def _full_job(mesh, poses, K, up, faces):
    """The full fit in a worker process, with its log lines."""
    lines = []
    fitted, info = full_fit(mesh, poses, K, _QUICK["masks"], up, faces, lines.append)
    return fitted, info, lines


def finished(futures, wait=True, label=None, on_error=None):
    """The quick fits that are done, or all of them with wait; a failed one is skipped."""
    for lab, i, mesh, image, fut in futures:
        if (label is not None and lab != label) or not (wait or fut.done()):
            continue
        try:
            res = fut.result()
        except Exception as e:
            if on_error is not None:
                on_error(i, e)
            continue
        yield lab, i, mesh, image, res


def shape_difference(a, b, far=0.08):
    """How much two placed guesses differ: the share of either surface far from the other one."""
    # far means 8 % of the object's size: a handle only one has counts, small everyday differences do not
    from scipy.spatial import cKDTree
    limit = far * np.linalg.norm(np.ptp(np.vstack([a, b]), axis=0))
    return float(max((cKDTree(b).query(a)[0] > limit).mean(), (cKDTree(a).query(b)[0] > limit).mean()))


def rival_guess(scored, points):
    """A guess that fits about as well as the best but has another shape, or None."""
    # then the video cannot tell which shape is right, usually because that part was not filmed
    if len(scored) < 2:
        return None
    best_score, best_i = scored[0][:2]
    for score, i, *_ in scored[1:]:
        if best_score - score > TIE:
            break
        diff = shape_difference(points[best_i], points[i])
        if diff > SHAPE_DIFF:
            return i, score, diff
    return None


TIE = 0.02                # quick fit outline matches this close count as a tie
SHAPE_DIFF = 0.02         # tied guesses with more than this share of surface apart are different shapes
GOOD_ENOUGH = 0.90        # a quick fit this good: no 3rd TripoSG guess and no Hunyuan3D-2mv


class EarlyFullFit:
    """The full fit of the leading guess, started early while Hunyuan3D-2mv uses the card and the processor is idle."""
    # used only if that guess still wins afterwards, else stopped; the result is the same either way

    def __init__(self, futures, jury_pending, pose_sets, masks, faces):
        self.key = self.pool = self.result = None
        self.thread = threading.Thread(target=self._start, daemon=True,
                                       args=(list(futures), jury_pending, pose_sets, masks, faces))
        self.thread.start()

    def _start(self, futures, jury_pending, pose_sets, masks, faces):
        """Find the leader and start its full fit in another process."""
        import multiprocessing
        leader = {}                               # the best guess for each camera set
        for label, i, mesh, _, (score, *_) in finished(futures):
            if label not in leader or score > leader[label][0]:
                leader[label] = (score, i, mesh)
        # the same decision fit_best makes, on these guesses
        label = video_choice({lab: v[0] for lab, v in leader.items()}, [s[0] for s in pose_sets],
                             jury_pending)[0]
        if label not in leader:
            return
        _, i, mesh = leader[label]
        _, poses, K, up = next(s for s in pose_sets if s[0] == label)
        self.pool = multiprocessing.get_context("spawn").Pool(1, initializer=_quick_init, initargs=(masks,))
        self.result = self.pool.apply_async(_full_job, (mesh, poses, K, up, faces))
        self.key = (label, i)

    def take(self, label, i):
        """The early fit's result if it was of this guess with these cameras, else None."""
        self.thread.join()
        if self.key != (label, i):
            self.stop()
            return None
        try:
            return self.result.get()
        finally:
            self.stop()

    def stop(self):
        """Stop the early fit and its process."""
        self.thread.join()
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None


def make_guesses(run, masks, cams):
    """Make the guesses one at a time on the card, each quick fitted on the processor as soon as it exists."""
    args, log, images = run.args, run.log, run.images
    n_views = args.views if cams.poses is not None else 1
    picks = pick_frames(masks, n_views, max(3, len(images) // (2 * n_views)), images, cams.angles)
    hy_views = hunyuan_views(run, cams, picks[0])
    n_candidates = len(picks) + (hy_views is not None)
    pipe = load_pipeline()
    log(f"TripoSG ready (max {args.max_gpu_gb} GB)")
    g = types.SimpleNamespace(list=[], futures=[], pool=None, pose_sets=[], early=None)
    if cams.poses is not None and (n_candidates > 1 or cams.jury_pending is not None or cams.as_found):
        g.pose_sets = pose_sets(cams)
    if g.pose_sets:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        workers = max(1, min(n_candidates * len(g.pose_sets), (os.cpu_count() or 2) // 2))   # half the processor's cores
        g.pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_quick_init, initargs=(masks,))

    def quick_fit(i, mesh, image):
        """Send one guess to the workers, once for every camera set."""
        g.list.append((i, mesh, image))
        for label, p, Kp, up_p in g.pose_sets:
            g.futures.append((label, i, mesh, image, g.pool.submit(_quick_job, mesh, p, Kp, up_p)))

    def good_enough(wait=False):
        """The best quick fit so far if it reaches 90 %, else None."""
        best = max((res[0] for *_, res in finished(g.futures, wait)), default=0.0)
        return best if best >= GOOD_ENOUGH else None
    try:
        for n, i in enumerate(picks):
            if n >= 2 and good_enough() is not None:     # at least 2 guesses, because the tie check needs them
                log(f"a guess already matches the outlines {good_enough():.0%}: no more guesses needed")
                break
            image = object_image(images[i], masks[i])
            mesh = generate(pipe, image)
            log(f"guess from frame {i}: {len(mesh.faces)} triangles")
            quick_fit(i, mesh, image)
    except BaseException:
        if g.pool is not None:
            g.pool.shutdown(cancel_futures=True)
        raise
    del pipe
    free_gpu()                                   # else about 0.8 GB stays on the GPU during Hunyuan3D-2mv
    if hy_views is not None and len(g.list) >= 2 and good_enough(wait=True) is not None:
        log(f"a guess already matches the outlines {good_enough(wait=True):.0%}: Hunyuan3D-2mv skipped "
            f"(about 2 minutes saved)")
        hy_views = None
    if hy_views is not None:                     # other programs may have taken memory since the start
        short = gpu_memory_warning(HUNYUAN_NEED_GB)
        if short:                                # it would spill into normal memory: 20 minutes, not 2
            run.warn(short + "; Hunyuan3D-2mv skipped, TripoSG guesses only")
            hy_views = None
    if hy_views is not None:
        if g.futures:                            # the CPU is free while Hunyuan3D-2mv runs
            g.early = EarlyFullFit(g.futures, cams.jury_pending, g.pose_sets, masks, args.faces)
        mesh = hunyuan_guess(run, masks, hy_views)
        if mesh is not None:
            quick_fit(HUNYUAN, mesh, object_image(images[picks[0]], masks[picks[0]]))
    return g


def hunyuan_views(run, cams, front):
    """The frames for Hunyuan3D-2mv's views, or None if it cannot or need not run."""
    if cams.poses is None:
        return None
    if not hunyuan.available():
        run.log("Hunyuan3D-2mv not set up (third_party/Hunyuan3D-2); TripoSG guesses only")
        return None
    views = hunyuan.choose_views(cams.poses, front, up_direction(cams.poses), look_at_point(cams.poses))
    if len(views) < 2:
        run.log("Hunyuan3D-2mv: the video shows the object from one side only; skipped")
        return None
    return views


def pose_sets(cams):
    """The camera sets each guess is quick fitted with, so the video can judge them too."""
    main = LOOP_CLOSED if cams.as_found else (SFM if cams.jury_pending is not None else "")
    sets = [(main, cams.poses, cams.K)]          # the set in use comes first
    if cams.as_found:                            # the closed loop against SfM's path as found
        sets.append((AS_FOUND, cams.as_found[0], cams.K))
    if cams.jury_pending is not None:            # the jury is still out: VGGT's set too
        sets.append((VGGT, cams.witness[0], cams.witness[1]))
    return [(label, p, Kp, up_direction(p)) for label, p, Kp in sets]


def hunyuan_guess(run, masks, views):
    """Hunyuan3D-2mv's guess from these views, or None when it stopped or failed."""
    log = run.log
    log("Hunyuan3D-2mv: one guess from " + ", ".join(f"{v} (frame {f})" for v, f in views.items())
        + " (GPU, about 100 s) ...")
    try:
        mesh = hunyuan.generate(run.images, masks, views)
    except hunyuan.TooSlow as e:                 # memory filled up while it ran
        run.warn(f"warning: Hunyuan3D-2mv stopped, {e} - {CLOSE_GPU_APPS}; TripoSG guesses only")
    except Exception as e:                       # out of memory, missing weights, ...
        log(f"   Hunyuan3D-2mv failed ({type(e).__name__}: {e}); TripoSG guesses only")
    else:
        log(f"guess from Hunyuan3D-2mv: {len(mesh.faces)} triangles")
        return mesh
    free_gpu()                                   # stopped or failed: the error still held about 5 GB
    return None
