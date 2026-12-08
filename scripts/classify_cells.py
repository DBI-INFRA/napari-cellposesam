#!/usr/bin/env python3
"""
classify_cells.py - sort segmented cells into groups with a random-forest classifier.

You mark a few example cells of each type in napari (one Points layer per type),
the script measures every cell (size, shape, intensity/colour), learns the types
from your examples, and assigns a type to every cell in every image.

  train    learn the types from example cells on one image, report which features
           separate them, classify that image and save the classifier
  apply    classify every image in a folder with a saved classifier
  cluster  group cells without examples (k-means or Gaussian mixture) and, if you
           have manual groups, report how well the clusters match them

Examples:
  python classify_cells.py train --image raw/sample.tif --masks seg/sample_masks.tif \
      --examples examples/ --out classes/ --pixel-size 0.65
  python classify_cells.py apply --model classes/cell_classifier.joblib \
      --images raw/ --masks seg/ --out classes/ --pixel-size 0.65

Examples come either from napari Points layers (--examples: a folder with one CSV per
type, saved with File > Save Selected Layers...; the file name is the type name), or from
a table with a label column and a group column (--classes), such as a masks layer's
features table with the MANUAL_CLUSTER_ID groups drawn in the clusters plotter:
  python classify_cells.py train --image raw/sample.tif --masks seg/sample_masks.tif \
      --classes sample_features.csv --class-names "1=outer,2=middle,3=inner" --out classes/
  python classify_cells.py cluster --image raw/sample.tif --masks seg/sample_masks.tif \
      --classes sample_features.csv --out clusters/

Requires: numpy, pandas, scikit-image, scikit-learn, scipy, matplotlib, tifffile, joblib
(pip install scikit-learn pandas scikit-image tifffile joblib).
"""
import argparse
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("classify_cells")
IMG_EXT = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


def read_image(path):
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        return tifffile.imread(path)
    from skimage.io import imread

    return imread(path)


def intensity_channels_last(img, labels_shape):
    """Return the intensity image with channels last, matching the label image's shape."""
    img = np.asarray(img)
    if img.shape == tuple(labels_shape):
        return img
    if img.ndim == len(labels_shape) + 1:
        if img.shape[:-1] == tuple(labels_shape):  # Y X C (e.g. RGB)
            return img
        if img.shape[1:] == tuple(labels_shape):  # C Y X
            return np.moveaxis(img, 0, -1)
    raise SystemExit(f"image shape {img.shape} does not match masks shape {tuple(labels_shape)}")


def measure(labels, image, pixel_size=1.0):
    """One row per cell: size, shape and intensity features."""
    from skimage.measure import regionprops_table

    labels = np.asarray(labels).astype(np.int32)
    image = intensity_channels_last(image, labels.shape)
    is3d = labels.ndim == 3
    props = ["label", "area", "axis_major_length", "axis_minor_length", "solidity", "extent",
             "intensity_mean", "intensity_min", "intensity_max", "centroid"]
    if not is3d:
        props += ["perimeter", "eccentricity"]
    try:  # scikit-image >= 0.23 measures intensity_std itself
        t = pd.DataFrame(regionprops_table(labels, intensity_image=image, properties=props + ["intensity_std"]))
    except (AttributeError, KeyError, ValueError):
        t = pd.DataFrame(regionprops_table(labels, intensity_image=image, properties=props,
                                           extra_properties=(intensity_std,)))
    unit = pixel_size ** (3 if is3d else 2)
    t["size_um"] = t["area"] * unit  # µm² (2D) or µm³ (3D) when --pixel-size is given
    t["aspect_ratio"] = t["axis_major_length"] / t["axis_minor_length"].replace(0, np.nan)
    if not is3d:
        t["circularity"] = (4 * math.pi * t["area"] / t["perimeter"].replace(0, np.nan) ** 2).clip(upper=1)
    return t.fillna(0)


def intensity_std(region_mask, intensity):
    """Fallback for scikit-image < 0.23."""
    return np.std(intensity[region_mask], axis=0)


def feature_columns(table):
    skip = {"label"} | {c for c in table.columns if c.startswith("centroid")}
    return [c for c in table.columns if c not in skip]


def read_examples(folder, labels, points_scale=1.0):
    """{label: class} from napari Points CSVs, one file per class."""
    rows = []
    for f in sorted(Path(folder).glob("*.csv")):
        pts = pd.read_csv(f)
        axes = sorted(c for c in pts.columns if c.startswith("axis-"))
        if len(axes) != labels.ndim:
            raise SystemExit(f"{f.name}: {len(axes)}D points but {labels.ndim}D masks")
        coords = np.rint(pts[axes].to_numpy() / points_scale).astype(int)
        inside = np.all((coords >= 0) & (coords < np.array(labels.shape)), axis=1)
        ids = np.zeros(len(coords), int)
        ids[inside] = labels[tuple(coords[inside].T)]
        n_bg = int((ids == 0).sum())
        if n_bg:
            log.warning("%s: %d of %d points are not on a cell and are ignored", f.name, n_bg, len(ids))
        if len(ids) and n_bg > 0.5 * len(ids):
            log.warning("most points miss the cells: if the image has a physical scale in napari, "
                        "pass --points-scale <pixel size>")
        rows += [{"label": int(i), "class": f.stem} for i in ids if i > 0]
    if not rows:
        raise SystemExit(f"no usable example points in {folder}")
    ex = pd.DataFrame(rows).drop_duplicates()
    clash = ex[ex.duplicated("label", keep=False)]
    if len(clash):
        log.warning("cells marked as more than one class are ignored: %s", sorted(clash["label"].unique()))
        ex = ex[~ex["label"].isin(clash["label"])]
    return ex


def read_class_table(path, column="MANUAL_CLUSTER_ID", ignore=("0",), names=None):
    """{label: class} from a table with a label column and a group column (e.g. napari features)."""
    t = path.copy() if isinstance(path, pd.DataFrame) else pd.read_csv(path)
    if "label" not in t.columns or column not in t.columns:
        raise SystemExit(f"{path} needs columns 'label' and '{column}'; it has {list(t.columns)[:12]}...")
    t = t[["label", column]].dropna()
    vals = t[column]
    if pd.api.types.is_numeric_dtype(vals) and (vals == vals.round()).all():
        vals = vals.astype(int)
    t = pd.DataFrame({"label": t["label"].astype(int), "class": vals.astype(str)})
    t = t[~t["class"].isin([str(i) for i in ignore])]
    if names:
        t["class"] = t["class"].map(lambda c: names.get(c, c))
    if t.empty:
        raise SystemExit(f"no cells with a group in '{column}' of {path} (after ignoring {list(ignore)})")
    return t.drop_duplicates("label")


def parse_names(text):
    """'1=outer,2=inner' -> {'1': 'outer', '2': 'inner'}"""
    if not text:
        return None
    try:
        return dict((k.strip(), v.strip()) for k, v in (item.split("=", 1) for item in text.split(",")))
    except ValueError:
        raise SystemExit(f"--class-names must look like 1=outer,2=inner, not {text!r}")


def feature_separation(train, feats, importance):
    """Per feature: how strongly it differs between the groups, plus the median in each group."""
    from scipy.stats import kruskal

    classes = sorted(train["class"].unique())
    n, k = len(train), len(classes)
    rows = []
    for f, imp in zip(feats, importance):
        groups = [train.loc[train["class"] == c, f].to_numpy() for c in classes]
        try:
            h, p = kruskal(*groups)
        except ValueError:  # all values identical
            h, p = 0.0, 1.0
        row = {"feature": f, "rf_importance": round(float(imp), 4),
               "effect_size_eta2": round(max(0.0, (h - k + 1) / (n - k)), 4) if n > k else 0.0,
               "kruskal_p": float(f"{p:.3g}")}
        row.update({f"median_{c}": round(float(np.median(g)), 4) for c, g in zip(classes, groups)})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("rf_importance", ascending=False)


def plot_top_features(train, sep, path, n=6):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure  # no pyplot, so this is safe to call inside napari

    top = sep["feature"].head(n).tolist()
    classes = sorted(train["class"].unique())
    cols = 3
    fig = Figure(figsize=(4 * cols, 3.2 * math.ceil(len(top) / cols)))
    FigureCanvasAgg(fig)
    axes = fig.subplots(math.ceil(len(top) / cols), cols, squeeze=False)
    for ax, f in zip(axes.flat, top):
        ax.boxplot([train.loc[train["class"] == c, f] for c in classes], showfliers=False)
        ax.set_xticks(range(1, len(classes) + 1), classes, rotation=30, ha="right")
        ax.set_title(f, fontsize=10)
    for ax in list(axes.flat)[len(top):]:
        ax.axis("off")
    fig.suptitle("Features that best separate the groups (by random-forest importance)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def cross_validate(model, X, y, out, names=None, images=None):
    """Accuracy on cells the classifier did not see, as a confusion matrix and per-group report.
    y holds integer codes; names[code] is the group name."""
    from sklearn.base import clone
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    folds = min(5, int(pd.Series(y).value_counts().min()))
    if folds < 2:
        log.warning("too few examples in some group for cross-validation; skipped")
        return
    pred = cross_val_predict(clone(model), X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=0))
    if names is not None:  # report group names, not codes
        y, pred = np.asarray(names, dtype=object)[y], np.asarray(names, dtype=object)[pred]
    classes = sorted(set(y))
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=classes), index=[f"true_{c}" for c in classes],
                      columns=[f"predicted_{c}" for c in classes])
    cm.to_csv(out / "confusion_matrix.csv")
    rep = pd.DataFrame(classification_report(y, pred, labels=classes, output_dict=True, zero_division=0)).T
    rep.round(3).to_csv(out / "classification_report.csv")
    log.info("%d-fold cross-validated accuracy: %.2f\n%s", folds, (pred == y).mean(), cm.to_string())
    if images is not None and len(set(images)) >= 2:
        # the test that matters for new slides: each image classified by a model trained on the others
        from sklearn.model_selection import LeaveOneGroupOut

        y_codes = np.asarray([{n: i for i, n in enumerate(names)}[v] for v in y]) if names is not None else y
        pred_img = cross_val_predict(clone(model), X, y_codes, cv=LeaveOneGroupOut(), groups=images)
        if names is not None:
            pred_img = np.asarray(names, dtype=object)[pred_img]
        rows = [{"image": im, "cells": int((images == im).sum()),
                 "accuracy_when_left_out": round(float((pred_img[images == im] == y[images == im]).mean()), 3)}
                for im in sorted(set(images))]
        pd.DataFrame(rows).to_csv(out / "per_image_accuracy.csv", index=False)
        log.info("accuracy on each image when trained only on the other images:\n%s",
                 pd.DataFrame(rows).to_string(index=False))


def class_names(bundle):
    """Group names in the order of the classifier's probability columns. Classifiers are trained on
    integer codes (scikit-learn >= 1.9 rejects numeric-looking text labels with balanced class weights)
    and keep the names in bundle['classes']; older saved classifiers have the names as model.classes_."""
    m = bundle["model"]
    if "classes" in bundle:
        return [bundle["classes"][int(i)] for i in m.classes_]
    return list(m.classes_)


def classify(bundle, table):
    X = table[bundle["features"]].to_numpy()
    proba = bundle["model"].predict_proba(X)
    out = table.copy()
    names = np.asarray(class_names(bundle), dtype=object)
    out.insert(1, "class", names[proba.argmax(1)])
    out.insert(2, "probability", proba.max(1).round(3))
    for k, c in enumerate(names):
        out[f"p_{c}"] = proba[:, k].round(3)
    return out


def write_outputs(stem, labels, result, classes, out, summary_rows, kind="class"):
    import tifffile

    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / f"{stem}_{kind}{'es' if kind == 'class' else 's'}.csv", index=False)
    # class map: 0 = background, 1..K = class in the order of `classes`, for viewing as a napari Labels layer
    lut = np.zeros(int(labels.max()) + 1, np.uint8)
    code = {c: i + 1 for i, c in enumerate(classes)}
    lut[result["label"].to_numpy()] = result[kind].map(code).to_numpy()
    class_map = lut[labels]
    tifffile.imwrite(out / f"{stem}_{kind}_map.tif", class_map, compression="zlib")
    n = len(result)
    for c in classes:
        sel = result[result[kind] == c]
        summary_rows.append({"file": stem, kind: c, f"{kind}_map_value": code[c], "count": len(sel),
                             "fraction": round(len(sel) / n, 4) if n else 0,
                             "median_size_um": round(float(sel["size_um"].median()), 3) if len(sel) else ""})
    log.info("%s: %s", stem, ", ".join(f"{c} {int((result[kind] == c).sum())}" for c in classes))
    return class_map


def train_classifier(table, ex, out, ndim, pixel_size=1.0, image="image", previous=None, group_names=""):
    """Fit the random forest on example cells, write the reports and the classifier. Returns the bundle.

    image: name of the image these examples come from. previous: the training table stored in an earlier
    classifier (bundle["training"]); its cells from other images are kept, its cells from this image are
    replaced by the current examples, so training can continue image by image."""
    from joblib import dump
    from sklearn.ensemble import RandomForestClassifier

    feats = feature_columns(table)
    train = ex.merge(table, on="label")
    if len(train) < len(ex):
        log.warning("%d example labels are not in the masks image; check that the masks are the same "
                    "segmentation the groups were drawn on", len(ex) - len(train))
    train.insert(0, "image", str(image))
    train["pixel_size"] = pixel_size
    if previous is not None and len(previous):
        missing = [c for c in feats if c not in previous.columns]
        if missing:
            raise SystemExit("the earlier training data has different measurements (e.g. a different number of "
                             f"colour channels: missing {missing[:4]}); start a new classifier for these images")
        prev = previous[previous["image"].astype(str) != str(image)]
        if len(prev):
            log.info("adding %d example cells from %d earlier image(s): %s", len(prev), prev["image"].nunique(),
                     ", ".join(sorted(prev["image"].astype(str).unique())))
            if "pixel_size" in prev.columns and not np.allclose(prev["pixel_size"].astype(float), pixel_size):
                log.warning("earlier images were measured at a different pixel size (%s µm/px); pixel-based "
                            "features (area, lengths) won't match", sorted(prev["pixel_size"].unique()))
            new = sorted(set(train["class"].astype(str)) - set(prev["class"].astype(str)))
            if new:
                log.warning("groups that only this image has: %s. If they are groups from earlier images, "
                            "give them the same names", ", ".join(new))
            cols = ["image", "label", "class", "pixel_size"] + feats
            prev = prev.assign(pixel_size=prev["pixel_size"] if "pixel_size" in prev.columns else np.nan)
            train = pd.concat([prev[cols], train[cols]], ignore_index=True)
    counts = train["class"].value_counts()
    log.info("examples per class: %s", ", ".join(f"{c} {n}" for c, n in counts.items()))
    if counts.size < 2:
        raise SystemExit("need examples of at least two classes")
    if counts.min() < 10:
        log.warning("fewer than 10 examples for some classes; 20-50 per class gives a more reliable classifier")
    feats = feature_columns(table)
    model = RandomForestClassifier(n_estimators=500, class_weight="balanced", oob_score=True,
                                   random_state=0, n_jobs=-1)
    names = sorted(train["class"].astype(str).unique())
    y = train["class"].astype(str).map({c: i for i, c in enumerate(names)}).to_numpy()
    model.fit(train[feats].to_numpy(), y)
    log.info("out-of-bag accuracy on your examples: %.2f (estimate of accuracy on unseen cells)", model.oob_score_)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cross_validate(model, train[feats].to_numpy(), y, out, names, images=train["image"].astype(str).to_numpy())
    sep = feature_separation(train, feats, model.feature_importances_)
    sep.to_csv(out / "feature_separation.csv", index=False)
    plot_top_features(train, sep, out / "top_features.png")
    log.info("features that separate the groups best:\n%s",
             sep.head(8)[["feature", "rf_importance", "effect_size_eta2"]].to_string(index=False))
    keep = ["image", "label", "class", "pixel_size"] + feats
    bundle = {"model": model, "classes": names, "features": feats, "ndim": ndim, "pixel_size": pixel_size,
              "training": train[keep].reset_index(drop=True), "group_names": group_names}
    log.info("training data: %d cells from %d image(s)", len(train), train["image"].nunique())
    dump(bundle, out / "cell_classifier.joblib")
    train.to_csv(out / "training_examples.csv", index=False)
    log.info("saved %s", out / "cell_classifier.joblib")
    return bundle


def classify_and_save(bundle, table, labels, stem, out):
    """Classify one image's cells and write its table, class map and class_summary.csv."""
    result = classify(bundle, table)
    summary = []
    class_map = write_outputs(stem, labels, result, class_names(bundle), Path(out), summary)
    pd.DataFrame(summary).to_csv(Path(out) / "class_summary.csv", index=False)
    return result, class_map


def cmd_train(a):
    labels = np.asarray(read_image(a.masks)).astype(np.int32)
    table = measure(labels, read_image(a.image), a.pixel_size)
    if a.classes:
        ex = read_class_table(a.classes, a.class_column, a.ignore, parse_names(a.class_names))
    else:
        ex = read_examples(a.examples, labels, a.points_scale)
    previous = None
    if a.add_to:
        from joblib import load

        previous = load(a.add_to).get("training")
        if previous is None:
            log.warning("%s has no stored training data (trained before this version); training on this image only",
                        a.add_to)
    stem = Path(a.masks).stem.removesuffix("_masks")
    bundle = train_classifier(table, ex, a.out, labels.ndim, a.pixel_size, image=stem, previous=previous,
                              group_names=a.class_names or "")
    classify_and_save(bundle, table, labels, Path(a.masks).stem.removesuffix("_masks"), a.out)


def cmd_apply(a):
    from joblib import load

    bundle = load(a.model)
    if a.pixel_size != bundle["pixel_size"]:
        log.warning("--pixel-size %s differs from training (%s); size features will not match",
                    a.pixel_size, bundle["pixel_size"])
    out, summary = Path(a.out), []
    mask_files = sorted(p for p in Path(a.masks).iterdir() if p.stem.endswith("_masks") and p.suffix.lower() in IMG_EXT)
    if not mask_files:
        raise SystemExit(f"no *_masks.tif files in {a.masks}")
    for mf in mask_files:
        stem = mf.stem.removesuffix("_masks")
        img_path = next((Path(a.images) / f"{stem}{e}" for e in IMG_EXT if (Path(a.images) / f"{stem}{e}").exists()), None)
        if img_path is None:
            log.warning("no image named %s.* in %s; skipped", stem, a.images)
            continue
        labels = np.asarray(read_image(mf)).astype(np.int32)
        if labels.ndim != bundle["ndim"]:
            log.warning("%s is %dD but the classifier was trained on %dD; skipped", mf.name, labels.ndim, bundle["ndim"])
            continue
        table = measure(labels, read_image(img_path), a.pixel_size)
        write_outputs(stem, labels, classify(bundle, table), class_names(bundle), out, summary)
    pd.DataFrame(summary).to_csv(out / "class_summary.csv", index=False)
    log.info("wrote %s", out / "class_summary.csv")


def cluster_cells(table, labels, out, stem, manual=None, method="kmeans", k=None, max_k=8):
    """Cluster cells on standardized features; compare with manual groups if given.
    Returns (result table with a 'cluster' column, cluster map)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    feats = feature_columns(table)
    X = StandardScaler().fit_transform(table[feats].to_numpy())
    if len(X) < 3:
        raise SystemExit("need at least 3 cells to cluster")

    def fit(n):
        if method == "gmm":
            return GaussianMixture(n, covariance_type="full", n_init=3, random_state=0).fit(X).predict(X)
        return KMeans(n, n_init=10, random_state=0).fit_predict(X)

    sample = min(len(X), 5000)
    scores = []
    for n in range(2, min(max_k, len(X) - 1) + 1):
        c = fit(n)
        row = {"k": n, "silhouette": round(float(silhouette_score(X, c, sample_size=sample, random_state=0)), 4)}
        if manual is not None:
            m = table[["label"]].assign(cluster=c).merge(manual, on="label")
            row["agreement_with_groups_ARI"] = round(float(adjusted_rand_score(m["class"], m["cluster"])), 4)
        scores.append(row)
    scores = pd.DataFrame(scores)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "cluster_scores.csv", index=False)
    k = k or (manual["class"].nunique() if manual is not None else int(scores.loc[scores["silhouette"].idxmax(), "k"]))
    log.info("cluster quality by k (silhouette: higher = better separated%s):\n%s",
             "; ARI: 1 = clusters match your groups, 0 = no better than chance" if manual is not None else "",
             scores.to_string(index=False))
    c = fit(k) + 1
    result = table.copy()
    result.insert(1, "cluster", [f"cluster{i}" for i in c])
    names = [f"cluster{i}" for i in range(1, k + 1)]
    summary = []
    cluster_map = write_outputs(stem, labels, result, names, out, summary, kind="cluster")
    pd.DataFrame(summary).to_csv(out / "cluster_summary.csv", index=False)
    result.groupby("cluster")[feats].median().round(4).T.to_csv(out / "cluster_profiles.csv")
    if manual is not None:
        m = result[["label", "cluster"]].merge(manual, on="label")
        ct = pd.crosstab(m["class"], m["cluster"])
        ct.to_csv(out / "clusters_vs_groups.csv")
        log.info("k=%d: agreement with your groups (ARI) %.2f\ncells of each group (rows) in each cluster (columns):\n%s",
                 k, adjusted_rand_score(m["class"], m["cluster"]), ct.to_string())
    log.info("wrote %s", out)
    return result, cluster_map


def cmd_cluster(a):
    labels = np.asarray(read_image(a.masks)).astype(np.int32)
    table = measure(labels, read_image(a.image), a.pixel_size)
    manual = read_class_table(a.classes, a.class_column, a.ignore, parse_names(a.class_names)) if a.classes else None
    cluster_cells(table, labels, a.out, Path(a.masks).stem.removesuffix("_masks"), manual, a.method, a.k, a.max_k)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="learn cell types from example points")
    t.add_argument("--image", required=True, help="intensity image the examples were marked on")
    t.add_argument("--masks", required=True, help="its label image (<name>_masks.tif)")
    src = t.add_mutually_exclusive_group(required=True)
    src.add_argument("--examples", help="folder of napari Points CSVs, one per class")
    src.add_argument("--classes", help="table with a 'label' column and a group column (e.g. napari features CSV)")
    t.add_argument("--add-to", help="an earlier cell_classifier.joblib: keep its training cells from other images "
                                    "and add this image's (training continues image by image)")
    t.add_argument("--points-scale", type=float, default=1.0,
                   help="divide point coordinates by this (use the pixel size if napari showed the image in µm)")
    a_ = sub.add_parser("apply", help="classify a folder of images with a saved classifier")
    a_.add_argument("--model", required=True, help="cell_classifier.joblib from train")
    a_.add_argument("--images", required=True, help="folder of intensity images <name>.tif")
    a_.add_argument("--masks", required=True, help="folder of label images <name>_masks.tif")
    c_ = sub.add_parser("cluster", help="group cells without examples and compare with manual groups")
    c_.add_argument("--image", required=True, help="intensity image")
    c_.add_argument("--masks", required=True, help="its label image")
    c_.add_argument("--classes", help="optional table of manual groups to compare the clusters with")
    c_.add_argument("--method", choices=["kmeans", "gmm"], default="kmeans")
    c_.add_argument("--k", type=int, help="number of clusters (default: number of manual groups, "
                                           "else the k with the best silhouette)")
    c_.add_argument("--max-k", type=int, default=8, help="largest k to score (default 8)")
    for q in (t, c_):
        q.add_argument("--class-column", default="MANUAL_CLUSTER_ID", help="group column in --classes")
        q.add_argument("--ignore", nargs="*", default=["0"],
                       help="group values to leave out (default 0 = cells not in any group)")
        q.add_argument("--class-names", help="names for group numbers, e.g. 1=outer,2=middle,3=inner")
    for q in (t, a_, c_):
        q.add_argument("--out", required=True, help="output folder")
        q.add_argument("--pixel-size", type=float, default=1.0,
                       help="µm per pixel, for sizes in µm; use the same value for train and apply")
        q.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    {"train": cmd_train, "apply": cmd_apply, "cluster": cmd_cluster}[a.cmd](a)


if __name__ == "__main__":
    main()
