#!/usr/bin/env python3
"""
cellpose_pipeline.py - Cellpose-SAM workflow for annotating, training, segmenting
and quantifying a full 2D or 3D microscopy dataset.

Written for cellpose >= 4.2 (Cellpose-SAM; default model "cpsam_v2").

Subcommands (run `python cellpose_pipeline.py <cmd> -h` for all options):

  make-crops           Cut random YX / YZ / XZ training crops from volumes and split off a test set
  train                Fine-tune Cellpose-SAM on GUI annotations (_seg.npy) or _masks.tif labels
  evaluate             Score one or more models against held-out annotations (AP, precision, recall)
  segment              Batch-segment a folder of 2D images or 3D stacks (resumable)
  to-zarr              Convert a TIFF or HDF5 volume to a chunked zarr array (for segment-distributed)
  segment-distributed  Blockwise segmentation of larger-than-memory zarr volumes
  quantify             Per-object measurements in physical units (works on TIFF masks or label zarrs)

Every subcommand accepts --config params.json (or .yaml): keys are option names
(dashes or underscores), values become defaults; flags on the command line win.

Typical sequence (see the SOP for the full procedure):

  python cellpose_pipeline.py make-crops --input raw/ --out crops --anisotropy 4.0
  # ... annotate crops/test (and crops/train) in the Cellpose GUI (python -m cellpose) ...
  python cellpose_pipeline.py evaluate --test-dir crops/test --models cpsam_v2 --out qc   # baseline
  python cellpose_pipeline.py train --train-dir crops/train --test-dir crops/test --model-name brain_nuclei_v1
  python cellpose_pipeline.py evaluate --test-dir crops/test --models cpsam_v2 crops/train/models/brain_nuclei_v1 --out qc
  python cellpose_pipeline.py segment --input raw/ --out seg/ --model crops/train/models/brain_nuclei_v1 --do-3d --anisotropy 4.0
  python cellpose_pipeline.py quantify --masks seg/ --images raw/ --voxel-size 4.0 1.0 1.0 --out quant/

Requirements: pip install "cellpose[gui]" scikit-image; for segment-distributed also
pip install "cellpose[distributed]" "zarr<3"; for HDF5 input pip install h5py hdf5plugin.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import inspect
import json
import logging
import math
import os
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("cellpose_pipeline")

IMG_EXT = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
TIF_EXT = (".tif", ".tiff")
# file stems ending in these are labels/outputs, never input images
NON_IMAGE_SUFFIXES = ("_masks", "_seg", "_flows", "_cp_masks", "_outlines", "_pred")


# --------------------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------------------
def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


def package_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "not installed"


def environment_info() -> dict:
    info = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cellpose": package_version("cellpose"),
        "torch": package_version("torch"),
        "numpy": np.__version__,
    }
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info["gpu"] = "Apple MPS"
        else:
            info["gpu"] = "none (CPU)"
    except Exception:
        pass
    return info


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def params(a) -> dict:
    return {k: v for k, v in vars(a).items() if k != "func"}


def n_objects(lab) -> int:
    u = np.unique(lab)
    return int((u > 0).sum())


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def list_images(folder: Path, img_filter: str = "") -> list[Path]:
    """Image files in a folder, skipping label/output files (_masks, _seg, _flows ...)."""
    folder = Path(folder)
    out = []
    for f in sorted(folder.iterdir()):
        if not f.is_file() or f.suffix.lower() not in IMG_EXT:
            continue
        if any(f.stem.endswith(s) for s in NON_IMAGE_SUFFIXES):
            continue
        if img_filter and not f.stem.endswith(img_filter):
            continue
        out.append(f)
    return out


def gather_inputs(path: str, img_filter: str = "") -> list[Path]:
    p = Path(path)
    if p.is_dir() and p.suffix != ".zarr":
        files = list_images(p, img_filter)
        files += sorted(d for d in p.iterdir() if d.is_dir() and d.suffix == ".zarr")
        return files
    if p.exists():
        return [p]
    raise FileNotFoundError(path)


def read_image(path: Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() in TIF_EXT:
        import tifffile

        return tifffile.imread(path)
    from skimage.io import imread

    return imread(path)


def open_array(path: Path, mode: str = "r"):
    """Lazily open a large array: zarr directory, memory-mapped TIFF, or (fallback) full TIFF."""
    path = Path(path)
    if path.suffix == ".zarr" or (path.is_dir() and ((path / ".zarray").exists() or (path / "zarr.json").exists())):
        import zarr

        return zarr.open(str(path), mode=mode)
    if path.suffix.lower() in TIF_EXT:
        import tifffile

        try:
            return tifffile.memmap(path, mode="r")
        except Exception:  # compressed / tiled TIFFs cannot be memory-mapped
            log.info("%s cannot be memory-mapped (compressed?), loading into RAM", path.name)
            return tifffile.imread(path)
    return read_image(path)


def save_labels_tif(path: Path, masks: np.ndarray) -> None:
    import tifffile

    masks = np.asarray(masks)
    dtype = np.uint16 if masks.max(initial=0) < 65535 else np.uint32
    tifffile.imwrite(path, masks.astype(dtype), compression="zlib")


def flow_smooth_arg(values):
    if values is None:
        return 0
    if len(values) == 1:
        return float(values[0])
    if len(values) == 3:
        return [float(v) for v in values]
    raise SystemExit("--flow3d-smooth takes 1 value or 3 values (Z Y X)")


def normalize_arg(a) -> dict | bool:
    norm = {}
    if getattr(a, "tile_norm", 0):
        norm["tile_norm_blocksize"] = int(a.tile_norm)
    if getattr(a, "norm_percentile", None):
        norm["percentile"] = [float(v) for v in a.norm_percentile]
    return norm if norm else True


def require(a, *names):
    missing = [n for n in names if getattr(a, n, None) in (None, "", [])]
    if missing:
        raise SystemExit("missing required option(s): " + ", ".join("--" + m.replace("_", "-") for m in missing))


def use_bf16(use_gpu: bool) -> bool:
    """bfloat16 only on CUDA: older macOS has no bfloat16 on Apple GPUs (MPS), and on CPUs it is slow"""
    import torch

    return use_gpu and torch.cuda.is_available()


def gpu_available() -> bool:
    import torch

    return torch.cuda.is_available() or (getattr(torch.backends, "mps", None) is not None
                                         and torch.backends.mps.is_available())


def validate_model(model: str) -> None:
    """cellpose silently falls back to the default model for unknown names; refuse instead."""
    from cellpose import models

    known = list(models.MODEL_NAMES) + list(models.get_user_models())
    if not Path(model).exists() and model not in known:
        raise SystemExit(f"model '{model}' is neither a file nor a known model ({', '.join(known)})")


def load_model(model: str, cpu: bool):
    from cellpose import models

    validate_model(model)
    use_gpu = (not cpu) and gpu_available()
    log.info("loading model %s on %s", model, "GPU" if use_gpu else "CPU")
    return models.CellposeModel(gpu=use_gpu, pretrained_model=model, use_bfloat16=use_bf16(use_gpu))


# --------------------------------------------------------------------------------------
# volume access helper (handles z / channel axis anywhere, lazy arrays)
# --------------------------------------------------------------------------------------
class Volume:
    """Wraps a 2D/3D (+channel) array so crops can be cut lazily as (H, W) or (C, H, W)."""

    def __init__(self, arr, z_axis=0, channel_axis=None, channels=None):
        self.arr = arr
        nd = arr.ndim
        self.c = channel_axis % nd if channel_axis is not None else None
        spatial = [i for i in range(nd) if i != self.c]
        if len(spatial) == 2:
            self.z = None
            self.y, self.x = spatial
        elif len(spatial) == 3:
            self.z = z_axis % nd if z_axis is not None else spatial[0]
            if self.z not in spatial:
                raise ValueError("z_axis cannot equal channel_axis")
            self.y, self.x = [i for i in spatial if i != self.z]
        else:
            raise ValueError(f"expected 2 or 3 spatial dimensions, got array of shape {arr.shape}")
        self.channels = channels
        self.Z = arr.shape[self.z] if self.z is not None else 1
        self.Y = arr.shape[self.y]
        self.X = arr.shape[self.x]

    def take(self, zs, ys, xs) -> np.ndarray:
        """zs/ys/xs are ints or slices; returns spatial dims in Z, Y, X order (ints dropped), channels first."""
        idx = [slice(None)] * self.arr.ndim
        if self.z is not None:
            idx[self.z] = zs
        idx[self.y] = ys
        idx[self.x] = xs
        out = np.asarray(self.arr[tuple(idx)])
        # remaining axes, in original order, after integer indexing
        kept = [ax for ax in range(self.arr.ndim) if not isinstance(idx[ax], (int, np.integer))]
        order_names = {self.z: "z", self.y: "y", self.x: "x", self.c: "c"}
        names = [order_names[ax] for ax in kept]
        target = (["c"] if "c" in names else []) + [n for n in ("z", "y", "x") if n in names]
        out = np.transpose(out, [names.index(n) for n in target])
        if "c" in names and self.channels is not None:
            out = out[list(self.channels)]
        return out

    def sample_for_threshold(self, rng, n_planes=8, step=4) -> np.ndarray:
        zs = rng.choice(self.Z, size=min(n_planes, self.Z), replace=False)
        planes = [self.take(int(z), slice(None, None, step), slice(None, None, step)) for z in zs]
        planes = [p if p.ndim == 2 else p.max(axis=0) for p in planes]
        return np.concatenate([p.ravel() for p in planes])


# --------------------------------------------------------------------------------------
# make-crops
# --------------------------------------------------------------------------------------
def _resample_z(sub: np.ndarray, factor: float) -> np.ndarray:
    """Upsample the Z axis (axis -2 of an (..., Z, L) crop) by `factor` with linear interpolation."""
    if abs(factor - 1.0) < 1e-6:
        return sub
    from scipy.ndimage import zoom

    zoom_f = [1.0] * sub.ndim
    zoom_f[-2] = factor
    out = zoom(sub.astype(np.float32), zoom_f, order=1)
    if np.issubdtype(sub.dtype, np.integer):
        info = np.iinfo(sub.dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(sub.dtype)


def _random_crop(vol: Volume, plane: str, size: int, aniso: float, rng):
    if plane == "yx":
        cy, cx = min(size, vol.Y), min(size, vol.X)
        z = int(rng.integers(vol.Z))
        y0 = int(rng.integers(0, vol.Y - cy + 1))
        x0 = int(rng.integers(0, vol.X - cx + 1))
        zsel = z if vol.z is not None else 0
        crop = vol.take(zsel, slice(y0, y0 + cy), slice(x0, x0 + cx))
        return crop, (z, y0, x0)
    if vol.z is None or vol.Z < 2:
        return None, None
    nz = min(vol.Z, int(math.ceil(size / aniso)))  # source planes needed for `size` rows after upsampling
    z0 = int(rng.integers(0, vol.Z - nz + 1))
    if plane == "xz":  # fixed y, image rows = Z, columns = X
        cl = min(size, vol.X)
        y = int(rng.integers(vol.Y))
        x0 = int(rng.integers(0, vol.X - cl + 1))
        sub = vol.take(slice(z0, z0 + nz), y, slice(x0, x0 + cl))
        pos = (z0, y, x0)
    else:  # "yz": fixed x, rows = Z, columns = Y
        cl = min(size, vol.Y)
        x = int(rng.integers(vol.X))
        y0 = int(rng.integers(0, vol.Y - cl + 1))
        sub = vol.take(slice(z0, z0 + nz), slice(y0, y0 + cl), x)
        pos = (z0, y0, x)
    sub = _resample_z(sub, aniso)
    return sub[..., :size, :], pos


def cmd_make_crops(a):
    require(a, "input", "out")
    import tifffile

    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    for split in ("train", "test"):
        (out / split).mkdir(parents=True, exist_ok=True)
    inputs = gather_inputs(a.input, a.img_filter)
    if not inputs:
        raise SystemExit(f"no images found in {a.input}")

    crops = []  # (volume_stem, plane, idx, array, pos)
    for path in inputs:
        vol = Volume(open_array(path), z_axis=a.z_axis, channel_axis=a.channel_axis, channels=a.channels)
        planes = a.planes if vol.z is not None else ["yx"]
        thr = None
        if a.min_foreground > 0:
            from skimage.filters import threshold_otsu

            sample = vol.sample_for_threshold(rng)
            thr = float(threshold_otsu(sample)) if sample.min() != sample.max() else float(sample.max())
        log.info("%s: shape Z=%d Y=%d X=%d, planes=%s, foreground threshold=%s",
                 path.name, vol.Z, vol.Y, vol.X, planes, thr)
        for plane in planes:
            got, tries = 0, 0
            while got < a.n_per_plane and tries < a.n_per_plane * 50:
                tries += 1
                crop, pos = _random_crop(vol, plane, a.crop_size, a.anisotropy, rng)
                if crop is None:
                    log.warning("%s: volume too thin for %s crops, skipping", path.name, plane)
                    break
                if thr is not None:
                    sig = crop if crop.ndim == 2 else crop.max(axis=0)
                    if (sig > thr).mean() < a.min_foreground:
                        continue
                crops.append((path.stem, plane, got, crop, pos))
                got += 1
            if got < a.n_per_plane:
                log.warning("%s %s: only %d/%d crops passed the foreground filter",
                            path.name, plane, got, a.n_per_plane)

    if not crops:
        raise SystemExit("no crops were produced; lower --min-foreground or check the input")

    # train / test split
    n = len(crops)
    if a.split_by == "volume":
        stems = sorted({c[0] for c in crops})
        n_test_vol = max(1, round(a.test_fraction * len(stems))) if a.test_fraction > 0 and len(stems) > 1 else 0
        test_stems = set(rng.choice(stems, size=n_test_vol, replace=False)) if n_test_vol else set()
        is_test = [c[0] in test_stems for c in crops]
        if a.test_fraction > 0 and len(stems) == 1:
            log.warning("--split-by volume needs >1 volume; falling back to a per-crop split")
            a.split_by = "crop"
    if a.split_by == "crop":
        n_test = max(1, round(a.test_fraction * n)) if a.test_fraction > 0 and n > 1 else 0
        test_idx = set(rng.choice(n, size=n_test, replace=False).tolist()) if n_test else set()
        is_test = [i in test_idx for i in range(n)]

    manifest = []
    for (stem, plane, idx, crop, pos), test in zip(crops, is_test):
        split = "test" if test else "train"
        name = f"{stem}_{plane}{idx:03d}.tif"
        meta = {"axes": "CYX" if crop.ndim == 3 else "YX"}
        tifffile.imwrite(out / split / name, crop, metadata=meta)
        manifest.append({"file": f"{split}/{name}", "source": stem, "plane": plane,
                         "z": pos[0], "y": pos[1], "x": pos[2], "shape": "x".join(map(str, crop.shape))})
    write_csv(out / "crops_manifest.csv", manifest)
    write_json(out / "crops_params.json", {**params(a), "env": environment_info()})
    n_test_written = sum(is_test)
    log.info("wrote %d train and %d test crops to %s", n - n_test_written, n_test_written, out)


# --------------------------------------------------------------------------------------
# labelled data loading (train / evaluate)
# --------------------------------------------------------------------------------------
def find_label(img: Path, mask_filter: str, img_filter: str = "") -> Path | None:
    base = img.stem[: -len(img_filter)] if img_filter and img.stem.endswith(img_filter) else img.stem
    if mask_filter.endswith(".npy"):
        cand = img.parent / f"{base}{mask_filter}"
        return cand if cand.exists() else None
    for ext in (".tif", ".tiff", ".png"):
        cand = img.parent / f"{base}{mask_filter}{ext}"
        if cand.exists():
            return cand
    return None


def read_label(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        dat = np.load(path, allow_pickle=True).item()
        return np.asarray(dat["masks"])
    return np.asarray(read_image(path))


def load_labelled(folder: str, mask_filter: str, img_filter: str = ""):
    """Returns images (H, W, 3), integer label images (H, W) and names; unlabelled images are skipped."""
    from cellpose import transforms

    images, labels, names, skipped = [], [], [], []
    for f in list_images(Path(folder), img_filter):
        lab_path = find_label(f, mask_filter, img_filter)
        if lab_path is None:
            skipped.append(f.name)
            continue
        img = transforms.convert_image(read_image(f), channel_axis=None, z_axis=None)
        if img.shape[-1] < 3:  # cellpose models take 3 channels; pad missing ones with zeros
            img = np.concatenate([img, np.zeros(img.shape[:2] + (3 - img.shape[-1],), img.dtype)], axis=-1)
        img = img[..., :3]
        lab = read_label(lab_path).squeeze()
        if lab.shape != img.shape[:2]:
            raise SystemExit(f"{f.name}: label shape {lab.shape} != image shape {img.shape[:2]}")
        images.append(img)
        labels.append(lab.astype(np.int32))
        names.append(f.name)
    if skipped:
        log.warning("%d image(s) in %s have no %s labels and were skipped: %s%s",
                    len(skipped), folder, mask_filter, ", ".join(skipped[:5]),
                    " ..." if len(skipped) > 5 else "")
    return images, labels, names


# --------------------------------------------------------------------------------------
# train
# --------------------------------------------------------------------------------------
def cmd_train(a):
    require(a, "train_dir", "model_name")
    from cellpose import io, train

    io.logger_setup()
    imgs, labels, names = load_labelled(a.train_dir, a.mask_filter, a.img_filter)
    if not imgs:
        raise SystemExit(f"no labelled training images in {a.train_dir}")
    test_imgs = test_labels = None
    if a.test_dir:
        test_imgs, test_labels, test_names = load_labelled(a.test_dir, a.mask_filter, a.img_filter)
        test_imgs, test_labels = (test_imgs or None), (test_labels or None)
    n_rois = sum(n_objects(l) for l in labels)
    log.info("training on %d images (%d ROIs)%s", len(imgs), n_rois,
             f", validating on {len(test_imgs)}" if test_imgs else "")
    if n_rois < 100:
        log.warning("only %d training ROIs; fine-tuning usually needs at least ~100-200", n_rois)

    model = load_model(a.base_model, a.cpu)
    t0 = time.time()
    model_path, train_losses, test_losses = train.train_seg(
        model.net,
        train_data=imgs, train_labels=labels,
        test_data=test_imgs, test_labels=test_labels,
        channel_axis=-1,
        batch_size=a.batch_size, learning_rate=a.learning_rate, weight_decay=a.weight_decay,
        n_epochs=a.n_epochs, save_path=a.train_dir, save_every=a.save_every,
        min_train_masks=a.min_train_masks, model_name=a.model_name,
    )
    model_path = Path(model_path)
    rows = []
    for e in range(len(train_losses)):
        row = {"epoch": e, "train_loss": float(train_losses[e])}
        if test_losses is not None and e < len(test_losses) and test_losses[e] != 0:
            row["test_loss"] = float(test_losses[e])
        rows.append(row)
    write_csv(model_path.parent / f"{model_path.name}_losses.csv", rows)
    write_json(model_path.parent / f"{model_path.name}_training.json", {
        **params(a), "n_train_images": len(imgs), "n_train_rois": n_rois,
        "train_images": names, "minutes": round((time.time() - t0) / 60, 1),
        "model_path": str(model_path), "env": environment_info()})
    log.info("saved model to %s (%.1f min)", model_path, (time.time() - t0) / 60)


# --------------------------------------------------------------------------------------
# evaluate
# --------------------------------------------------------------------------------------
def cmd_evaluate(a):
    require(a, "test_dir", "models", "out")
    from cellpose import metrics

    imgs, labels, names = load_labelled(a.test_dir, a.mask_filter, a.img_filter)
    if not imgs:
        raise SystemExit(f"no labelled test images in {a.test_dir}")
    thresholds = [float(t) for t in a.iou_thresholds]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per_image, summary = [], []
    for spec in a.models:
        preds = []
        if Path(spec).is_dir():
            # a folder of a second annotator's labels for the same test images -> annotator agreement
            for name in names:
                lab = find_label(Path(spec) / name, a.mask_filter, a.img_filter)
                if lab is None:
                    raise SystemExit(f"{spec} has no {a.mask_filter} label for {name}")
                preds.append(read_label(lab).squeeze().astype(np.int32))
            log.info("scoring annotations in %s against %s", spec, a.test_dir)
        else:
            model = load_model(spec, a.cpu)
            for img in imgs:
                m, _, _ = model.eval(img, channel_axis=-1, diameter=a.diameter, flow_threshold=a.flow_threshold,
                                     cellprob_threshold=a.cellprob_threshold, min_size=a.min_size,
                                     normalize=normalize_arg(a), batch_size=a.batch_size)
                preds.append(m)
        ap, tp, fp, fn = metrics.average_precision(labels, preds, threshold=thresholds)
        is_annot = Path(spec).is_dir()
        tag = ("annotator:" + str(spec).rstrip("/")) if is_annot else Path(spec).name
        if a.save_preds and not is_annot:
            pdir = out / f"pred_{tag}"
            pdir.mkdir(exist_ok=True)
            for name, m in zip(names, preds):
                save_labels_tif(pdir / f"{Path(name).stem}_pred.tif", m)
        for i, name in enumerate(names):
            row = {"model": tag, "image": name, "n_true": n_objects(labels[i]), "n_pred": n_objects(preds[i])}
            for j, t in enumerate(thresholds):
                row[f"AP@{t}"] = round(float(ap[i, j]), 4)
            row["tp@0.5"], row["fp@0.5"], row["fn@0.5"] = int(tp[i, 0]), int(fp[i, 0]), int(fn[i, 0])
            per_image.append(row)
        TP, FP, FN = tp.sum(0), fp.sum(0), fn.sum(0)
        srow = {"model": tag, "model_spec": spec, "n_images": len(names), "n_true": int(TP[0] + FN[0])}
        for j, t in enumerate(thresholds):
            srow[f"mean_AP@{t}"] = round(float(ap[:, j].mean()), 4)
        srow["precision@{}".format(thresholds[0])] = round(float(TP[0] / max(TP[0] + FP[0], 1)), 4)
        srow["recall@{}".format(thresholds[0])] = round(float(TP[0] / max(TP[0] + FN[0], 1)), 4)
        srow["errors_per_true@{}".format(thresholds[0])] = round(float((FP[0] + FN[0]) / max(TP[0] + FN[0], 1)), 4)
        summary.append(srow)
        log.info("%s: %s", tag, ", ".join(f"{k}={v}" for k, v in srow.items() if k.startswith(("mean", "prec", "rec", "err"))))
    write_csv(out / "eval_per_image.csv", per_image)
    write_csv(out / "eval_summary.csv", summary)
    write_json(out / "eval_params.json", {**params(a), "env": environment_info()})
    log.info("wrote %s and %s", out / "eval_summary.csv", out / "eval_per_image.csv")


# --------------------------------------------------------------------------------------
# progress display for model.eval
# --------------------------------------------------------------------------------------
def count_tiles(shape, bsize=256, augment=False, tile_overlap=0.1, rsz=None) -> int:
    """Number of network tiles cellpose's run_net makes for an image stack of shape (Lz, Ly, Lx, C)."""
    from cellpose import transforms

    Lz, Ly0, Lx0 = shape[:3]
    if rsz is not None:
        if not isinstance(rsz, (list, tuple, np.ndarray)):
            rsz = [rsz, rsz]
        Lyr, Lxr = int(Ly0 * rsz[0]), int(Lx0 * rsz[1])
    else:
        Lyr, Lxr = Ly0, Lx0
    ypad1, ypad2, xpad1, xpad2 = transforms.get_pad_yx(Lyr, Lxr, min_size=(bsize, bsize))
    Ly, Lx = Lyr + ypad1 + ypad2, Lxr + xpad1 + xpad2
    if augment:
        ny, nx = max(2, math.ceil(2.0 * Ly / bsize)), max(2, math.ceil(2.0 * Lx / bsize))
    else:
        ny = 1 if Ly <= bsize else math.ceil((1.0 + 2 * tile_overlap) * Ly / bsize)
        nx = 1 if Lx <= bsize else math.ceil((1.0 + 2 * tile_overlap) * Lx / bsize)
    return int(ny * nx * Lz)


def physical_memory_gb() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        return None


def preflight_2d(img: np.ndarray, kw: dict, name: str) -> None:
    """For 2D images: log the tile count and a rough memory need, and warn if it exceeds the machine's RAM."""
    if kw.get("do_3D") or kw.get("stitch_threshold"):
        return
    shape = np.shape(img)
    if len(shape) == 2:
        ly, lx = shape
    elif len(shape) == 3 and shape[-1] <= 4:  # Y X C (e.g. RGB)
        ly, lx = shape[:2]
    elif len(shape) == 3 and shape[0] <= 4:  # C Y X
        ly, lx = shape[1:]
    else:
        return  # a stack: no simple estimate
    rsz = 30.0 / kw["diameter"] if kw.get("diameter") else None
    tiles = count_tiles((1, ly, lx), rsz=rsz, augment=kw.get("augment", False))
    scale = (rsz or 1.0) ** 2
    # network input and output tiles (3 x 256 x 256 float32 each) + full-size flows and image copies
    need_gb = (tiles * 2 * 3 * 256 * 256 * 4 + ly * lx * scale * 3 * 4 * 3) / 1e9
    ram = physical_memory_gb()
    need = f"{need_gb:.1f} GB" if need_gb >= 1 else f"{need_gb * 1000:.0f} MB"
    log.info("%s: %d x %d px -> %d network tiles, needs roughly %s of memory%s", name, ly, lx, tiles,
             need, f" (this machine has {ram:.0f} GB)" if ram else "")
    if ram and need_gb > 0.6 * ram:
        log.warning("%s will likely run out of memory and slow to a crawl; crop it into smaller regions first",
                    name)


class CellposeProgress:
    """Live progress for model.eval: a bar over the network's tiles (with time remaining),
    then an elapsed-time counter while masks are computed from the flows."""

    def __init__(self, label: str = "", n_passes: int = 1, enabled: bool = True):
        self.label, self.n_passes, self.enabled = label, n_passes, enabled
        self.bar = None
        self.passes = 0
        self._orig = {}

    def __enter__(self):
        if not self.enabled:
            return self
        from cellpose import core, models

        self._core, self._models = core, models
        self._orig = {"run_net_core": core.run_net, "run_net_models": models.run_net,
                      "forward": core._forward, "compute_masks": models.CellposeModel._compute_masks}
        self._sig = inspect.signature(self._orig["run_net_core"])
        core.run_net = models.run_net = self._run_net  # run_3D looks run_net up in core
        core._forward = self._forward
        prog, orig_masks = self, self._orig["compute_masks"]

        def _compute_masks(model_self, *args, **kwargs):
            with prog._timer("computing masks"):
                return orig_masks(model_self, *args, **kwargs)

        models.CellposeModel._compute_masks = _compute_masks
        return self

    def __exit__(self, *exc):
        if self.enabled and self._orig:
            self._core.run_net = self._orig["run_net_core"]
            self._models.run_net = self._orig["run_net_models"]
            self._core._forward = self._orig["forward"]
            self._models.CellposeModel._compute_masks = self._orig["compute_masks"]
            self._close_bar()
        return False

    def _close_bar(self):
        if self.bar is not None:
            self.bar.close()
            self.bar = None

    def _run_net(self, *args, **kwargs):
        from tqdm import tqdm

        self._close_bar()
        self.passes += 1
        try:
            v = self._sig.bind(*args, **kwargs)
            v.apply_defaults()
            v = v.arguments
            total = count_tiles(np.shape(v["imgi"]), v["bsize"], v["augment"], v["tile_overlap"], v["rsz"])
        except Exception:  # a cellpose version with a different run_net: show a count without a total
            total = None
        desc = f"{self.label}: network"
        if self.n_passes > 1:
            desc += f" pass {min(self.passes, self.n_passes)}/{self.n_passes}"
        self.bar = tqdm(total=total, desc=desc, unit="tile", file=sys.stderr, dynamic_ncols=True, mininterval=0.5)
        try:
            return self._orig["run_net_core"](*args, **kwargs)
        finally:
            self._close_bar()

    def _forward(self, net, x):
        out = self._orig["forward"](net, x)
        if self.bar is not None:
            self.bar.update(len(x))
        return out

    @contextlib.contextmanager
    def _timer(self, what: str):
        from tqdm import tqdm

        bar = tqdm(total=None, desc=f"{self.label}: {what}", bar_format="{desc} ({elapsed} elapsed)",
                   file=sys.stderr, dynamic_ncols=True)
        stop = threading.Event()

        def tick():
            while not stop.wait(1.0):
                bar.refresh()

        thread = threading.Thread(target=tick, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
            bar.close()


# --------------------------------------------------------------------------------------
# segment (in-memory, one file at a time)
# --------------------------------------------------------------------------------------
def segment_eval_kwargs(a) -> dict:
    kw = dict(diameter=a.diameter, flow_threshold=a.flow_threshold, cellprob_threshold=a.cellprob_threshold,
              min_size=a.min_size, normalize=normalize_arg(a), batch_size=a.batch_size, augment=a.augment,
              channel_axis=a.channel_axis)
    z_axis = 0 if a.z_axis is None else a.z_axis  # cellpose requires z_axis for 3D input
    if a.do_3d:
        kw.update(do_3D=True, z_axis=z_axis, anisotropy=a.anisotropy, flow3D_smooth=flow_smooth_arg(a.flow3d_smooth))
    elif a.stitch_threshold > 0:
        kw.update(stitch_threshold=a.stitch_threshold, z_axis=z_axis)
    return kw


def cmd_segment(a):
    require(a, "input", "out", "model")
    from cellpose import io

    io.logger_setup()
    files = [f for f in gather_inputs(a.input, a.img_filter) if f.suffix != ".zarr"]
    if not files:
        raise SystemExit(f"no images found in {a.input}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = segment_eval_kwargs(a)
    write_json(out / "run_params.json", {**params(a), "eval_kwargs": kw, "env": environment_info()})
    model = load_model(a.model, a.cpu)

    log_path = out / "segment_log.csv"
    new_log = not log_path.exists()
    with open(log_path, "a", newline="") as lf:
        lw = csv.DictWriter(lf, fieldnames=["file", "shape", "n_objects", "seconds", "status"])
        if new_log:
            lw.writeheader()
        for k, f in enumerate(files, 1):
            dst = out / f"{f.stem}_masks.tif"
            if dst.exists() and not a.overwrite:
                log.info("[%d/%d] %s exists, skipping", k, len(files), dst.name)
                continue
            t0 = time.time()
            try:
                log.info("[%d/%d] reading %s", k, len(files), f.name)
                img = read_image(f)
                preflight_2d(img, kw, f.name)
                with CellposeProgress(f"[{k}/{len(files)}] {f.stem}", n_passes=3 if kw.get("do_3D") else 1,
                                      enabled=not a.no_progress):
                    masks, flows, _ = model.eval(img, **kw)
                save_labels_tif(dst, masks)
                if a.save_seg:  # _seg.npy beside the image, where the Cellpose GUI looks for it
                    io.masks_flows_to_seg(img, masks, flows, str(f))
                n_obj = int(np.asarray(masks).max())  # cellpose labels are sequential
                status = "ok"
            except Exception as e:  # keep going on a bad file, record it
                log.exception("%s failed", f.name)
                img, n_obj, status = None, 0, f"error: {e}"
            dt = time.time() - t0
            shape = "x".join(map(str, np.shape(img))) if img is not None else ""
            lw.writerow({"file": f.name, "shape": shape, "n_objects": n_obj, "seconds": round(dt, 1), "status": status})
            lf.flush()
            if status == "ok":
                log.info("[%d/%d] %s: %d objects in %.1fs", k, len(files), f.name, n_obj, dt)
            else:
                log.info("[%d/%d] %s: FAILED (%s), continuing", k, len(files), f.name, status)


# --------------------------------------------------------------------------------------
# to-zarr
# --------------------------------------------------------------------------------------
def _chunked_copy(src, dst_path: Path, chunks):
    import zarr

    chunks = tuple(int(c) for c in chunks)
    if len(chunks) != src.ndim:
        raise SystemExit(f"--chunks needs {src.ndim} values for an array of shape {src.shape}")
    dst = zarr.open(str(dst_path), mode="w", shape=src.shape, chunks=chunks, dtype=src.dtype)
    step = chunks[0]
    for z0 in range(0, src.shape[0], step):
        z1 = min(z0 + step, src.shape[0])
        dst[z0:z1] = np.asarray(src[z0:z1])
        log.info("copied planes %d-%d of %d", z0, z1, src.shape[0])
    return dst


def cmd_to_zarr(a):
    require(a, "input", "out")
    src_path = Path(a.input)
    if src_path.suffix.lower() in (".h5", ".hdf5", ".ims"):
        try:
            import hdf5plugin  # noqa: F401  (registers compression filters if installed)
        except ImportError:
            pass
        import h5py

        with h5py.File(src_path, "r") as h5:
            if not a.h5_dataset:
                names = []
                h5.visititems(lambda n, o: names.append(f"{n} {o.shape}") if isinstance(o, h5py.Dataset) else None)
                raise SystemExit("pass --h5-dataset; datasets in file:\n  " + "\n  ".join(names))
            _chunked_copy(h5[a.h5_dataset], Path(a.out), a.chunks)
    else:
        src = open_array(src_path)
        _chunked_copy(src, Path(a.out), a.chunks)
    log.info("wrote %s", a.out)


# --------------------------------------------------------------------------------------
# segment-distributed
# --------------------------------------------------------------------------------------
def cmd_segment_distributed(a):
    require(a, "model", "out")
    import zarr

    if int(zarr.__version__.split(".")[0]) >= 3 and not a.test_block:
        # cellpose 4.2's distributed module calls zarr.open(path, 'w', ...), which zarr 3 rejects
        raise SystemExit(f"zarr {zarr.__version__} is installed; cellpose's distributed module needs zarr 2. "
                         'Run: pip install "zarr<3"')
    from cellpose.contrib.distributed_segmentation import distributed_eval, process_block, wrap_folder_of_tiffs

    if a.tile_pattern:
        require(a, "block_index_pattern")
        arr = wrap_folder_of_tiffs(filname_pattern=a.tile_pattern, block_index_pattern=a.block_index_pattern)
    else:
        require(a, "input")
        arr = zarr.open(a.input, mode="r")
    if arr.ndim != 3:
        raise SystemExit(f"segment-distributed expects a single-channel ZYX array, got shape {arr.shape}")
    validate_model(a.model)
    use_gpu = (not a.cpu) and gpu_available()
    model_kwargs = {"gpu": use_gpu, "pretrained_model": a.model, "use_bfloat16": use_bf16(use_gpu)}
    eval_kwargs = {"diameter": a.diameter, "do_3D": True, "z_axis": 0, "anisotropy": a.anisotropy,
                   "min_size": a.min_size, "cellprob_threshold": a.cellprob_threshold,
                   "flow3D_smooth": flow_smooth_arg(a.flow3d_smooth), "normalize": normalize_arg(a),
                   "batch_size": a.batch_size}
    blocksize = tuple(int(b) for b in a.blocksize)
    out = Path(a.out)
    meta_dir = out.parent if out.suffix == ".zarr" else out
    meta_dir.mkdir(parents=True, exist_ok=True)

    if a.test_block:
        import tifffile

        overlap = int(a.diameter * 2)
        starts = [max(0, s // 2 - b // 2) for s, b in zip(arr.shape, blocksize)]
        crop = tuple(slice(max(0, s - overlap), min(n, s + b + overlap))
                     for s, b, n in zip(starts, blocksize, arr.shape))
        log.info("test block at %s (overlap %d)", crop, overlap)
        segments, boxes, box_ids = process_block(
            block_index=(0, 0, 0), crop=crop, input_zarr=arr, model_kwargs=model_kwargs,
            eval_kwargs=eval_kwargs, blocksize=blocksize, overlap=overlap, output_zarr=None, test_mode=True)
        tifffile.imwrite(meta_dir / "test_block_image.tif", np.asarray(arr[crop]))
        save_labels_tif(meta_dir / "test_block_masks.tif", segments)
        log.info("test block: %d objects -> %s", int(np.asarray(segments).max()), meta_dir)
        return

    mask = None
    if a.mask:
        mask = np.asarray(open_array(Path(a.mask))) > 0
    from cellpose.contrib.distributed_segmentation import get_block_crops

    n_blocks = len(get_block_crops(arr.shape, blocksize, int(a.diameter * 2), mask)[0])
    if n_blocks < 2:
        # cellpose 4.2's block-merging step fails when there is nothing to merge
        raise SystemExit(f"only {n_blocks} block to process with --blocksize {a.blocksize}"
                         f"{' and this mask' if mask is not None else ''}; use `segment` for a volume this size, "
                         "or a smaller --blocksize")
    log.info("%d blocks to process", n_blocks)
    cluster_kwargs = {"n_workers": a.n_workers, "ncpus": a.ncpus, "memory_limit": a.memory_limit,
                      "threads_per_worker": 1}
    if a.cluster_kwargs:
        cluster_kwargs = json.loads(a.cluster_kwargs)
    write_json(meta_dir / "distributed_params.json", {
        **params(a), "model_kwargs": model_kwargs, "eval_kwargs": eval_kwargs,
        "cluster_kwargs": cluster_kwargs, "input_shape": arr.shape, "env": environment_info()})
    t0 = time.time()
    segments, boxes = distributed_eval(
        input_zarr=arr, blocksize=blocksize, write_path=str(out), mask=mask,
        model_kwargs=model_kwargs, eval_kwargs=eval_kwargs, cluster_kwargs=cluster_kwargs,
        temporary_directory=a.temp_dir)
    rows = [{"order": i, "z0": b[0].start, "z1": b[0].stop, "y0": b[1].start, "y1": b[1].stop,
             "x0": b[2].start, "x1": b[2].stop} for i, b in enumerate(boxes)]
    write_csv(meta_dir / "bounding_boxes.csv", rows)
    log.info("segmented %d objects in %.1f min -> %s", len(boxes), (time.time() - t0) / 60, out)


# --------------------------------------------------------------------------------------
# quantify (blockwise, exact, works for in-memory or larger-than-memory label arrays)
# --------------------------------------------------------------------------------------
def _as_zyx(arr):
    if arr.ndim == 2:
        return np.asarray(arr)[None]
    if arr.ndim == 3:
        return arr
    raise ValueError(f"labels must be 2D or 3D, got shape {arr.shape}")


def _intensity_channels(arr, channel_axis, spatial_shape):
    """Split an intensity array into per-channel ZYX views (lazy where possible)."""
    if channel_axis is None:
        chans = [arr]
    else:
        ca = channel_axis % arr.ndim
        chans = []
        for c in range(arr.shape[ca]):
            idx = [slice(None)] * arr.ndim
            idx[ca] = c
            chans.append(arr[tuple(idx)])
    chans = [_as_zyx(c) for c in chans]
    for c in chans:
        if tuple(c.shape) != tuple(spatial_shape):
            raise SystemExit(f"intensity shape {c.shape} does not match labels {spatial_shape}; "
                             "set --channel-axis for multi-channel images")
    return chans


def measure_labels(labels, intensities=(), block=(64, 512, 512)):
    """Per-label voxel count, centroid, bounding box and mean/max intensity, accumulated block by block."""
    labels = _as_zyx(labels)
    Z, Y, X = labels.shape
    nc = len(intensities)
    parts = []
    for z0 in range(0, Z, block[0]):
        for y0 in range(0, Y, block[1]):
            for x0 in range(0, X, block[2]):
                sl = (slice(z0, min(z0 + block[0], Z)), slice(y0, min(y0 + block[1], Y)),
                      slice(x0, min(x0 + block[2], X)))
                lab = np.asarray(labels[sl])
                fg = lab > 0
                if not fg.any():
                    continue
                zz, yy, xx = np.nonzero(fg)
                ids, inv = np.unique(lab[fg], return_inverse=True)
                n = len(ids)
                cnt = np.bincount(inv, minlength=n).astype(np.float64)
                gz, gy, gx = zz + z0, yy + y0, xx + x0
                p = {"id": ids, "count": cnt,
                     "sz": np.bincount(inv, gz, n), "sy": np.bincount(inv, gy, n), "sx": np.bincount(inv, gx, n)}
                for key, g in (("z", gz), ("y", gy), ("x", gx)):
                    mn = np.full(n, np.iinfo(np.int64).max)
                    mx = np.full(n, -1, np.int64)
                    np.minimum.at(mn, inv, g)
                    np.maximum.at(mx, inv, g)
                    p[f"{key}min"], p[f"{key}max"] = mn, mx
                for c, arr in enumerate(intensities):
                    v = np.asarray(arr[sl])[fg].astype(np.float64)
                    p[f"isum{c}"] = np.bincount(inv, v, n)
                    m = np.full(n, -np.inf)
                    np.maximum.at(m, inv, v)
                    p[f"imax{c}"] = m
                parts.append(p)
    if not parts:
        return {}
    allp = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(allp["id"], kind="stable")
    allp = {k: v[order] for k, v in allp.items()}
    ids, start = np.unique(allp["id"], return_index=True)
    res = {"label": ids}
    for k in ("count", "sz", "sy", "sx") + tuple(f"isum{c}" for c in range(nc)):
        res[k] = np.add.reduceat(allp[k], start)
    for k in ("zmin", "ymin", "xmin"):
        res[k] = np.minimum.reduceat(allp[k], start)
    for k in ("zmax", "ymax", "xmax") + tuple(f"imax{c}" for c in range(nc)):
        res[k] = np.maximum.reduceat(allp[k], start)
    res["shape"] = (Z, Y, X)
    return res


def measurements_to_rows(res, spacing, is3d, channel_names):
    if not res:
        return []
    Z, Y, X = res["shape"]
    sz, sy, sx = spacing
    unit_vol = sz * sy * sx if is3d else sy * sx
    rows = []
    for i, lab in enumerate(res["label"]):
        n = res["count"][i]
        cz, cy, cx = res["sz"][i] / n, res["sy"][i] / n, res["sx"][i] / n
        size = n * unit_vol
        eqd = (6 * size / math.pi) ** (1 / 3) if is3d else math.sqrt(4 * size / math.pi)
        touches = (res["ymin"][i] == 0 or res["xmin"][i] == 0 or res["ymax"][i] == Y - 1 or res["xmax"][i] == X - 1
                   or (is3d and (res["zmin"][i] == 0 or res["zmax"][i] == Z - 1)))
        row = {"label": int(lab), "n_voxels" if is3d else "n_pixels": int(n),
               "volume_um3" if is3d else "area_um2": round(size, 3), "eq_diameter_um": round(eqd, 3)}
        if is3d:
            row.update({"centroid_z_px": round(cz, 2)})
        row.update({"centroid_y_px": round(cy, 2), "centroid_x_px": round(cx, 2)})
        if is3d:
            row["centroid_z_um"] = round(cz * sz, 3)
        row.update({"centroid_y_um": round(cy * sy, 3), "centroid_x_um": round(cx * sx, 3)})
        if is3d:
            row.update({"bbox_z0": int(res["zmin"][i]), "bbox_z1": int(res["zmax"][i]) + 1})
        row.update({"bbox_y0": int(res["ymin"][i]), "bbox_y1": int(res["ymax"][i]) + 1,
                    "bbox_x0": int(res["xmin"][i]), "bbox_x1": int(res["xmax"][i]) + 1,
                    "touches_border": bool(touches)})
        for c, cname in enumerate(channel_names):
            row[f"mean_{cname}"] = round(res[f"isum{c}"][i] / n, 3)
            row[f"max_{cname}"] = round(float(res[f"imax{c}"][i]), 3)
        rows.append(row)
    return rows


def summarise(name, all_rows, rows, res, spacing, is3d):
    """Counts and density use all objects; size statistics use the objects kept after filtering."""
    key = "volume_um3" if is3d else "area_um2"
    sizes = np.array([r[key] for r in rows]) if rows else np.zeros(0)
    Z, Y, X = res["shape"] if res else (0, 0, 0)
    sz, sy, sx = spacing
    imaged = (Z * sz * Y * sy * X * sx) / 1e9 if is3d else (Y * sy * X * sx) / 1e6  # mm^3 or mm^2
    unit = "mm3" if is3d else "mm2"
    return {"file": name, "n_objects": len(all_rows),
            "n_touching_border": int(sum(r["touches_border"] for r in all_rows)),
            "n_kept_after_filters": len(rows),
            f"median_{key}": round(float(np.median(sizes)), 3) if len(sizes) else "",
            f"mean_{key}": round(float(sizes.mean()), 3) if len(sizes) else "",
            f"imaged_{unit}": round(imaged, 6),
            f"objects_per_{unit}_imaged": round(len(all_rows) / imaged, 1) if imaged else ""}


def cmd_quantify(a):
    require(a, "out")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []  # (name, labels_array, [intensity arrays], channel_names)
    if a.labels_zarr:
        labels = open_array(Path(a.labels_zarr))
        chans, cnames = [], []
        for j, p in enumerate(a.intensity_zarr or []):
            chans += _intensity_channels(open_array(Path(p)), None, _as_zyx(labels).shape)
            cnames.append(Path(p).stem or f"ch{j}")
        jobs.append((Path(a.labels_zarr).stem, labels, chans, cnames))
    else:
        require(a, "masks")
        mask_files = sorted(f for f in Path(a.masks).iterdir()
                            if f.suffix.lower() in TIF_EXT + (".png",) and f.stem.endswith("_masks"))
        if not mask_files:
            raise SystemExit(f"no *_masks.tif files in {a.masks}")
        for mf in mask_files:
            stem = mf.stem[: -len("_masks")]
            labels = open_array(mf)
            chans, cnames = [], []
            if a.images:
                cands = [Path(a.images) / f"{stem}{ext}" for ext in IMG_EXT]
                img_path = next((c for c in cands if c.exists()), None)
                if img_path is None:
                    log.warning("no intensity image for %s in %s", mf.name, a.images)
                else:
                    chans = _intensity_channels(open_array(img_path), a.channel_axis, _as_zyx(labels).shape)
                    cnames = [f"ch{c}" for c in range(len(chans))] if len(chans) > 1 else ["intensity"]
            jobs.append((stem, labels, chans, cnames))

    summaries = []
    for name, labels, chans, cnames in jobs:
        t0 = time.time()
        is3d = labels.ndim == 3 and labels.shape[0] > 1
        vs = [float(v) for v in a.voxel_size]
        spacing = (vs[0], vs[1], vs[2]) if len(vs) == 3 else (1.0, vs[0], vs[1])
        if is3d and len(vs) != 3:
            raise SystemExit("3D labels need --voxel-size Z Y X (um)")
        res = measure_labels(labels, chans, block=tuple(int(b) for b in a.block))
        rows = measurements_to_rows(res, spacing, is3d, cnames)
        all_rows = rows
        if a.exclude_border:
            rows = [r for r in rows if not r["touches_border"]]
        if a.min_volume:
            key = "volume_um3" if is3d else "area_um2"
            rows = [r for r in rows if r[key] >= a.min_volume]
        write_csv(out / f"{name}_objects.csv", rows)
        summaries.append(summarise(name, all_rows, rows, res, spacing, is3d))
        log.info("%s: %d objects (%.1fs)", name, len(rows), time.time() - t0)
    write_csv(out / "summary.csv", summaries)
    write_json(out / "quantify_params.json", {**params(a), "env": environment_info()})
    log.info("wrote %s", out / "summary.csv")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def add_model_args(p, default_model="cpsam_v2"):
    p.add_argument("--model", default=default_model,
                   help="built-in name (cpsam_v2, cpsam, cpdino) or path to a fine-tuned model. Default: %(default)s")
    p.add_argument("--cpu", action="store_true", help="force CPU even if a GPU is available")
    p.add_argument("--batch-size", type=int, default=8, help="256x256 tiles per GPU batch. Default: %(default)s")


def add_eval_args(p):
    p.add_argument("--diameter", type=float, default=None,
                   help="optional; cpsam is size-invariant, set only to rescale (image resized so cells are 30 px)")
    p.add_argument("--flow-threshold", type=float, default=0.4, help="2D only. Default: %(default)s")
    p.add_argument("--cellprob-threshold", type=float, default=0.0,
                   help="lower (e.g. -1) to find more/larger cells, raise to be stricter. Default: %(default)s")
    p.add_argument("--min-size", type=int, default=15, help="drop objects smaller than this (pixels/voxels)")
    p.add_argument("--tile-norm", type=int, default=0,
                   help="tile normalisation block size in px (e.g. 128) for uneven brightness; 0 = off")
    p.add_argument("--norm-percentile", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="intensity percentiles mapped to 0 and 1. Default: 1 99")


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="JSON or YAML file of option defaults")
    common.add_argument("-v", "--verbose", action="store_true")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    subs = {}

    p = sub.add_parser("make-crops", parents=[common], help="cut training/test crops from volumes")
    p.add_argument("--input", help="image/volume file, .zarr, or folder of them")
    p.add_argument("--out", help="output folder (gets train/ and test/)")
    p.add_argument("--img-filter", default="", help="only use images whose name ends with this")
    p.add_argument("--z-axis", type=int, default=0, help="Z axis of 3D input. Default: %(default)s")
    p.add_argument("--channel-axis", type=int, default=None, help="channel axis, if any")
    p.add_argument("--channels", type=int, nargs="+", help="channel indices to keep (max 3 are used by cellpose)")
    p.add_argument("--planes", nargs="+", default=["yx", "yz", "xz"], choices=["yx", "yz", "xz"])
    p.add_argument("--n-per-plane", type=int, default=4, help="crops per plane orientation per volume")
    p.add_argument("--crop-size", type=int, default=256, help="crop edge in px. Default: %(default)s")
    p.add_argument("--anisotropy", type=float, default=1.0,
                   help="Z step / XY pixel size; YZ/XZ crops are upsampled in Z by this factor")
    p.add_argument("--min-foreground", type=float, default=0.05,
                   help="reject crops with less than this fraction above an Otsu threshold (0 = keep all)")
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--split-by", choices=["crop", "volume"], default="crop",
                   help="hold out random crops, or whole volumes (better test of generalisation)")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_make_crops)
    subs["make-crops"] = p

    p = sub.add_parser("train", parents=[common], help="fine-tune Cellpose-SAM")
    p.add_argument("--train-dir", help="folder of images + labels; model saved to <train-dir>/models/")
    p.add_argument("--test-dir", help="held-out labelled folder for validation loss (optional)")
    p.add_argument("--model-name", help="name for the new model")
    p.add_argument("--base-model", default="cpsam_v2",
                   help="always start from a built-in model (cpsam_v2 or cpsam). Default: %(default)s")
    p.add_argument("--mask-filter", default="_seg.npy", help="label suffix: _seg.npy (GUI) or _masks. Default: %(default)s")
    p.add_argument("--img-filter", default="")
    p.add_argument("--n-epochs", type=int, default=100)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=1, help="1 fits on 8-12 GB GPUs. Default: %(default)s")
    p.add_argument("--min-train-masks", type=int, default=5)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--cpu", action="store_true")
    p.set_defaults(func=cmd_train)
    subs["train"] = p

    p = sub.add_parser("evaluate", parents=[common], help="score models on held-out annotations")
    p.add_argument("--test-dir", help="labelled held-out folder")
    p.add_argument("--models", nargs="+",
                   help="model names/paths (e.g. cpsam_v2 path/to/my_model); a folder instead = a second "
                        "annotator's labels for the same images, scored as annotator agreement")
    p.add_argument("--out", help="output folder for CSVs")
    p.add_argument("--mask-filter", default="_seg.npy")
    p.add_argument("--img-filter", default="")
    p.add_argument("--iou-thresholds", type=float, nargs="+", default=[0.5, 0.75, 0.9])
    p.add_argument("--save-preds", action="store_true", help="write predicted masks for visual comparison")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    add_eval_args(p)
    p.set_defaults(func=cmd_evaluate)
    subs["evaluate"] = p

    p = sub.add_parser("segment", parents=[common], help="batch-segment images or stacks")
    p.add_argument("--input", help="image file or folder")
    p.add_argument("--out", help="output folder for <name>_masks.tif")
    p.add_argument("--img-filter", default="")
    add_model_args(p)
    add_eval_args(p)
    p.add_argument("--do-3d", action="store_true", help="3D: flows on YX, ZY, ZX averaged, dynamics in 3D")
    p.add_argument("--stitch-threshold", type=float, default=0.0,
                   help="alternative to --do-3d: segment each plane in 2D and link by IoU >= this")
    p.add_argument("--z-axis", type=int, default=None, help="Z axis of 3D input (default: 0)")
    p.add_argument("--channel-axis", type=int, default=None, help="channel axis (default: guessed by cellpose)")
    p.add_argument("--anisotropy", type=float, default=None, help="Z step / XY pixel size")
    p.add_argument("--flow3d-smooth", type=float, nargs="+", help="Gaussian sigma for 3D flows: 1 value or Z Y X")
    p.add_argument("--augment", action="store_true", help="test-time flip augmentation (slower)")
    p.add_argument("--save-seg", action="store_true", help="also write <image>_seg.npy beside each image for the GUI")
    p.add_argument("--overwrite", action="store_true", help="redo images that already have masks")
    p.add_argument("--no-progress", action="store_true", help="hide the progress bars (e.g. when logging to a file)")
    p.set_defaults(func=cmd_segment)
    subs["segment"] = p

    p = sub.add_parser("to-zarr", parents=[common], help="convert TIFF/HDF5 volume to chunked zarr")
    p.add_argument("--input", help="TIFF, or HDF5 (.h5/.hdf5/.ims) file")
    p.add_argument("--h5-dataset", help="dataset path inside the HDF5 file (omit to list them)")
    p.add_argument("--out", help="output .zarr path")
    p.add_argument("--chunks", type=int, nargs="+", default=[256, 256, 256])
    p.set_defaults(func=cmd_to_zarr)
    subs["to-zarr"] = p

    p = sub.add_parser("segment-distributed", parents=[common], help="blockwise segmentation of huge volumes")
    p.add_argument("--input", help="single-channel ZYX zarr")
    p.add_argument("--tile-pattern", help="alternative input: glob of TIFF tiles, e.g. '/data/tiles/*.tif'")
    p.add_argument("--block-index-pattern", help=r"regex for tile grid position, e.g. '_(Z)(\d+)(Y)(\d+)(X)(\d+)'")
    p.add_argument("--out", help="output labels .zarr path")
    add_model_args(p)
    p.add_argument("--diameter", type=float, default=30,
                   help="block overlap = 2 x diameter; 30 = no rescaling for cpsam. Raise for objects > ~50 px")
    p.add_argument("--anisotropy", type=float, default=None)
    p.add_argument("--min-size", type=int, default=15)
    p.add_argument("--cellprob-threshold", type=float, default=0.0)
    p.add_argument("--flow3d-smooth", type=float, nargs="+")
    p.add_argument("--tile-norm", type=int, default=0)
    p.add_argument("--norm-percentile", type=float, nargs=2)
    p.add_argument("--blocksize", type=int, nargs=3, default=[256, 256, 256])
    p.add_argument("--mask", help="foreground mask (TIFF/zarr, any resolution, same field of view)")
    p.add_argument("--n-workers", type=int, default=1, help="one per GPU on a workstation")
    p.add_argument("--ncpus", type=int, default=8)
    p.add_argument("--memory-limit", default="64GB")
    p.add_argument("--cluster-kwargs", help="JSON dict passed to the dask cluster instead (e.g. LSF settings)")
    p.add_argument("--temp-dir", default=None, help="where temporary block files go (default: current dir)")
    p.add_argument("--test-block", action="store_true", help="segment only the central block and save it as TIFF")
    p.set_defaults(func=cmd_segment_distributed)
    subs["segment-distributed"] = p

    p = sub.add_parser("quantify", parents=[common], help="per-object measurements")
    p.add_argument("--masks", help="folder of <name>_masks.tif from `segment`")
    p.add_argument("--images", help="folder of matching intensity images <name>.tif (optional)")
    p.add_argument("--channel-axis", type=int, default=None, help="channel axis of the intensity images")
    p.add_argument("--labels-zarr", help="labels zarr from segment-distributed (instead of --masks)")
    p.add_argument("--intensity-zarr", nargs="+", help="one single-channel zarr per channel, same shape as labels")
    p.add_argument("--voxel-size", type=float, nargs="+", default=[1.0, 1.0, 1.0],
                   help="um per pixel: Z Y X for 3D, Y X for 2D")
    p.add_argument("--exclude-border", action="store_true", help="drop objects touching the image edge")
    p.add_argument("--min-volume", type=float, default=0.0, help="drop objects smaller than this (um^3 or um^2)")
    p.add_argument("--block", type=int, nargs=3, default=[64, 512, 512], help="processing block (Z Y X)")
    p.add_argument("--out", help="output folder")
    p.set_defaults(func=cmd_quantify)
    subs["quantify"] = p
    return parser, subs


def load_config(path: str) -> dict:
    with open(path) as f:
        if path.endswith((".yaml", ".yml")):
            import yaml

            cfg = yaml.safe_load(f)
        else:
            cfg = json.load(f)
    return {k.replace("-", "_"): v for k, v in (cfg or {}).items()}


def main(argv=None):
    parser, subs = build_parser()
    a = parser.parse_args(argv)
    if a.config:
        subs[a.command].set_defaults(**load_config(a.config))
        a = parser.parse_args(argv)
    setup_logging(a.verbose)
    a.func(a)


if __name__ == "__main__":
    main()
