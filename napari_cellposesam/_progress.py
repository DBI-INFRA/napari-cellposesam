"""Tile-level progress for cellpose runs in the napari-cellposesam widget.

While a run is active it wraps cellpose's
run_net (one call per image or 3D pass), _forward (one call per batch of tiles) and
_compute_masks, so the widget can show tiles done, seconds per tile and time left.
"""
import inspect
import math
import threading
import time


def _fmt(seconds):
    seconds = int(round(max(seconds, 0)))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {(seconds % 3600) // 60:02d} min"


def count_tiles(cp, shape, bsize=256, augment=False, tile_overlap=0.1, rsz=None):
    """Tiles cellpose v4's run_net makes for an image stack of shape (Lz, Ly, Lx, C)."""
    Lz, Ly0, Lx0 = shape[:3]
    if rsz is not None:
        if not isinstance(rsz, (list, tuple)) and not hasattr(rsz, "__len__"):
            rsz = [rsz, rsz]
        Lyr, Lxr = int(Ly0 * rsz[0]), int(Lx0 * rsz[1])
    else:
        Lyr, Lxr = Ly0, Lx0
    ypad1, ypad2, xpad1, xpad2 = cp.transforms.get_pad_yx(Lyr, Lxr, min_size=(bsize, bsize))
    Ly, Lx = Lyr + ypad1 + ypad2, Lxr + xpad1 + xpad2
    if augment:
        ny, nx = max(2, math.ceil(2.0 * Ly / bsize)), max(2, math.ceil(2.0 * Lx / bsize))
    else:
        ny = 1 if Ly <= bsize else math.ceil((1.0 + 2 * tile_overlap) * Ly / bsize)
        nx = 1 if Lx <= bsize else math.ceil((1.0 + 2 * tile_overlap) * Lx / bsize)
    return int(ny * nx * Lz)


class TileProgress:
    """Counts network tiles while a cellpose eval runs; status() describes where it is."""

    def __init__(self, cp, n_passes=1):
        self.cp, self.n_passes = cp, n_passes
        self.phase, self.passes = "starting", 0
        self.done, self.total = 0, None
        self.t_start = self.t_phase = time.time()
        self.t_first, self.done_first = None, 0  # after the first batch (excludes GPU warm-up)
        self._lock = threading.Lock()
        self._orig = {}

    # -- patching -------------------------------------------------------------------
    def __enter__(self):
        core, models = self.cp.core, self.cp.models
        run_net = getattr(core, "run_net", None)
        if run_net is not None:
            self._orig["core.run_net"] = run_net
            self._sig = inspect.signature(run_net)
            core.run_net = self._run_net  # run_3D looks run_net up in core
            if getattr(models, "run_net", None) is run_net:
                self._orig["models.run_net"] = run_net
                models.run_net = self._run_net
        if hasattr(core, "_forward"):
            self._orig["core._forward"] = core._forward
            core._forward = self._forward
        compute_masks = getattr(models.CellposeModel, "_compute_masks", None)
        if compute_masks is not None:
            self._orig["compute_masks"] = compute_masks
            prog = self

            def _compute_masks(model_self, *args, **kwargs):
                prog._set_phase("masks")
                try:
                    return compute_masks(model_self, *args, **kwargs)
                finally:
                    prog._set_phase("done")

            models.CellposeModel._compute_masks = _compute_masks
        return self

    def __exit__(self, *exc):
        core, models = self.cp.core, self.cp.models
        if "core.run_net" in self._orig:
            core.run_net = self._orig["core.run_net"]
        if "models.run_net" in self._orig:
            models.run_net = self._orig["models.run_net"]
        if "core._forward" in self._orig:
            core._forward = self._orig["core._forward"]
        if "compute_masks" in self._orig:
            models.CellposeModel._compute_masks = self._orig["compute_masks"]
        return False

    def _set_phase(self, phase):
        with self._lock:
            self.phase, self.t_phase = phase, time.time()

    def _run_net(self, *args, **kwargs):
        try:
            b = self._sig.bind(*args, **kwargs)
            b.apply_defaults()
            v = b.arguments
            total = count_tiles(self.cp, v["imgi"].shape, v["bsize"], v["augment"], v["tile_overlap"], v["rsz"])
        except Exception:  # another cellpose version: count tiles without a total
            total = None
        with self._lock:
            self.passes += 1
            self.phase, self.t_phase = "network", time.time()
            self.done, self.total = 0, total
            self.t_first, self.done_first = None, 0
        return self._orig["core.run_net"](*args, **kwargs)

    def _forward(self, net, x):
        out = self._orig["core._forward"](net, x)
        with self._lock:
            self.done += len(x)
            if self.t_first is None:
                self.t_first, self.done_first = time.time(), self.done
        return out

    # -- reporting ------------------------------------------------------------------
    def status(self):
        """(text, tiles done, tiles total or None) for the widget."""
        now = time.time()
        with self._lock:
            phase, done, total, passes = self.phase, self.done, self.total, self.passes
            t_phase, t_first, done_first = self.t_phase, self.t_first, self.done_first
        elapsed = f"{_fmt(now - self.t_start)} elapsed"
        if phase == "network":
            label = "network" + (f" pass {min(passes, self.n_passes)}/{self.n_passes}" if self.n_passes > 1 else "")
            if total is not None:
                total = max(total, done)
            if done == 0:
                return (f"{label}: first batch of tiles (includes GPU warm-up)… · {elapsed}", 0, total)
            if t_first is not None and done > done_first:
                per_tile = (now - t_first) / (done - done_first)  # steady state, after warm-up
            else:
                per_tile = (now - t_phase) / done
            parts = [f"{label}: {done}/{total} tiles" if total else f"{label}: {done} tiles",
                     f"{per_tile:.2f} s/tile"]
            if total:
                parts.append(f"~{_fmt(per_tile * (total - done))} left")
            parts.append(elapsed)
            return (" · ".join(parts), done, total)
        if phase == "masks":
            return (f"computing masks from flows… {_fmt(now - t_phase)} (no fixed length) · {elapsed}", 0, None)
        return (f"segmenting… · {elapsed}", 0, None)


def run_with_progress(fn, progress, interval=0.5):
    """Generator: runs fn() in a thread and yields progress.status() until it finishes; returns fn()."""
    result, error = {}, {}

    def target():
        try:
            try:
                import torch
                no_grad = torch.no_grad()  # no_grad is per thread, so set it here too
            except ImportError:
                import contextlib
                no_grad = contextlib.nullcontext()
            with no_grad, progress:
                result["value"] = fn()
        except BaseException as e:  # re-raised in the worker below
            error["e"] = e

    thread = threading.Thread(target=target, name="cellpose-eval", daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(interval)
        if thread.is_alive():
            yield progress.status()
    if "e" in error:
        raise error["e"]
    return result["value"]


def make_progress_bar():
    from qtpy.QtWidgets import QProgressBar

    bar = QProgressBar()
    bar.setTextVisible(True)
    bar.hide()
    return bar


def show_progress(bar, done, total):
    if total:
        bar.setRange(0, max(total, done))
        bar.setValue(done)
        bar.setFormat("%v / %m tiles (%p%)")
    else:
        bar.setRange(0, 0)  # moving "busy" bar when there is nothing to count
    bar.show()
