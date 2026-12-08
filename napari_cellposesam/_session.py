"""Save and reopen a napari session: layers, their tables, display settings and the Cell groups panel.

A session is a folder:
    session.json          layer order, display settings, panel settings
    layers/<name>.tif     label layers and images that don't come from a file on disk
    layers/<name>.csv     each layer's table (measurements, groups, predicted classes)
    layers/<name>.json    shapes and points

Images opened from a file are not copied; the session records the file path and reopens
it with the same reader (pass copy_images=True to copy them too). Every file is written to
a temporary name first and then renamed, so a crash or power cut during a save leaves the
previous save intact.

Drop a session folder or its session.json onto napari to reopen the layers; the panel's
"Open session…" also restores its own settings and classifier.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

MARKER = "napari_cell_groups_session"
VERSION = 1
SUPPORTED = ("image", "labels", "shapes", "points")


def _ltype(layer):
    return type(layer).__name__.lower()


def _safe(name, taken):
    base = re.sub(r"[^\w.-]+", "_", name).strip("_") or "layer"
    out, i = base, 1
    while out.lower() in taken:
        i += 1
        out = f"{base}_{i}"
    taken.add(out.lower())
    return out


def _atomic(path, write):
    """write(tmp_path) then rename over path."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    write(tmp)
    os.replace(tmp, path)


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def _source_path(layer):
    """The file an image was opened from: napari's record, or ours for a layer reopened from a session."""
    src = getattr(layer, "source", None)
    p, plugin = getattr(src, "path", None), getattr(src, "reader_plugin", None)
    if not p:
        md = getattr(layer, "metadata", {}) or {}
        p, plugin = md.get("cell_groups_source"), md.get("cell_groups_reader")
    return (str(p), plugin) if p and Path(p).exists() else (None, None)


def _common(layer):
    return {"name": layer.name, "visible": bool(layer.visible), "opacity": float(layer.opacity),
            "blending": str(layer.blending), "scale": _jsonable(np.asarray(layer.scale)),
            "translate": _jsonable(np.asarray(layer.translate))}


def snapshot(viewer, folder, dirty=None, copy_images=False, panel=None):
    """Collect what to write, in the GUI thread. Returns (manifest, writes); writes is a list of
    (path, kind, payload) for write_snapshot, which may run in a worker thread.
    dirty: set of layer ids changed since the last save (None = write everything)."""
    folder = Path(folder)
    old = {}
    if (folder / "session.json").exists():
        try:
            old = {e["name"]: e for e in json.loads((folder / "session.json").read_text())["layers"]}
        except Exception:
            old = {}
    taken, entries, writes, skipped = set(), [], [], []
    for layer in viewer.layers:
        kind = _ltype(layer)
        if kind not in SUPPORTED:
            skipped.append(f"{layer.name} ({kind})")
            continue
        e = {"type": kind, **_common(layer)}
        stem = _safe(layer.name, taken)
        changed = dirty is None or id(layer) in dirty
        prev = old.get(layer.name, {})

        def keep_or(rel, payload_fn, wkind):
            """Reuse the previous file when the layer didn't change, else schedule a write."""
            if not changed and prev.get(rel[0]) and (folder / prev[rel[0]]).exists():
                return prev[rel[0]]
            path = f"layers/{stem}{rel[1]}"
            writes.append((folder / path, wkind, payload_fn()))
            return path

        if kind == "image":
            e.update(rgb=bool(layer.rgb), colormap=layer.colormap.name,
                     contrast_limits=_jsonable(list(layer.contrast_limits)), gamma=float(layer.gamma))
            if layer.multiscale:
                e["multiscale"] = True
            path, plugin = _source_path(layer)
            data0 = layer.data[0] if layer.multiscale else layer.data
            e["shape"] = list(np.shape(data0))
            if path and not copy_images:
                e.update(source=path, reader=plugin)
            else:
                if path:
                    e.update(source=path, reader=plugin)
                e["file"] = keep_or(("file", ".tif"), lambda: np.asarray(data0), "tif_rgb" if layer.rgb else "tif")
        elif kind == "labels":
            data = layer.data[0] if getattr(layer, "multiscale", False) else layer.data
            e["file"] = keep_or(("file", ".tif"), lambda: np.array(data, copy=True), "tif")
        elif kind == "shapes":
            e["file"] = keep_or(("file", ".json"), lambda: {
                "data": [np.asarray(d).tolist() for d in layer.data],
                "shape_type": list(layer.shape_type),
                "edge_color": np.asarray(layer.edge_color).tolist(),
                "face_color": np.asarray(layer.face_color).tolist(),
                "edge_width": _jsonable(list(layer.edge_width)),
            }, "json")
        elif kind == "points":
            e["file"] = keep_or(("file", ".json"), lambda: {
                "data": np.asarray(layer.data).tolist(),
                "face_color": np.asarray(layer.face_color).tolist(),
                "size": np.asarray(layer.size).tolist(),
            }, "json")
        feats = getattr(layer, "features", None)
        if feats is not None and len(feats.columns):
            e["categorical"] = [c for c in feats.columns if isinstance(feats[c].dtype, pd.CategoricalDtype)]
            e["features"] = keep_or(("features", ".csv"), lambda: feats.copy(), "csv")
        entries.append(e)
    manifest = {MARKER: VERSION, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "layers": entries,
                "panel": panel or {}}
    return manifest, writes, skipped


def write_snapshot(folder, manifest, writes):
    """Write the files, then session.json last, then remove layer files no longer referenced."""
    import tifffile

    folder = Path(folder)
    (folder / "layers").mkdir(parents=True, exist_ok=True)
    nbytes = 0
    for path, kind, payload in writes:
        if kind in ("tif", "tif_rgb"):
            photometric = "rgb" if kind == "tif_rgb" else "minisblack"
            _atomic(path, lambda t, p=payload, ph=photometric: tifffile.imwrite(t, p, compression="zlib", photometric=ph))
            nbytes += payload.nbytes
        elif kind == "csv":
            _atomic(path, lambda t, p=payload: p.to_csv(t, index=False))
        else:
            _atomic(path, lambda t, p=payload: Path(t).write_text(json.dumps(p)))
    _atomic(folder / "session.json", lambda t: Path(t).write_text(json.dumps(manifest, indent=1)))
    used = {e.get(k) for e in manifest["layers"] for k in ("file", "features")}
    for f in (folder / "layers").iterdir():
        if f"layers/{f.name}" not in used and not f.name.startswith("."):
            f.unlink()
    return len(writes), nbytes


def save_session(viewer, folder, panel=None, copy_images=False):
    """Save everything now (no change tracking). Returns the manifest."""
    manifest, writes, _ = snapshot(viewer, folder, None, copy_images, panel)
    write_snapshot(folder, manifest, writes)
    return manifest


def _session_file(path):
    p = Path(path)
    if p.is_dir():
        p = p / "session.json"
    if p.name.endswith(".json") and p.is_file():
        try:
            if MARKER in json.loads(p.read_text()):
                return p
        except Exception:
            return None
    return None


def _read_image(e, folder, problems):
    """Reopen an image from its source file (same reader) or from the session copy."""
    want = tuple(e.get("shape", ()))
    src = e.get("source")
    if src and Path(src).exists():
        errors = []
        for plugin in dict.fromkeys([e.get("reader"), None]):  # the original reader, then any reader
            try:
                import npe2

                for data, meta, ltype in npe2.read([src], stack=False, plugin_name=plugin):
                    meta = meta or {}
                    d0 = data[0] if meta.get("multiscale") or isinstance(data, list) else data
                    if (ltype or "image") == "image" and tuple(np.shape(d0)) == want:
                        return data
            except Exception as err:  # noqa: BLE001
                errors.append(str(err))
        if Path(src).suffix.lower() in (".tif", ".tiff"):
            try:
                import tifffile

                data = tifffile.imread(src)
                if tuple(data.shape) == want:
                    return data
            except Exception as err:  # noqa: BLE001
                errors.append(str(err))
        problems.append(f"{e['name']}: could not reopen {src} with the same shape {list(want)}"
                        + (f" ({errors[-1]})" if errors else ""))
    if e.get("file") and (folder / e["file"]).exists():
        import tifffile

        return tifffile.imread(folder / e["file"])
    problems.append(f"{e['name']}: image file not found ({src or e.get('file')}); layer skipped. If the original "
                    "moved, edit its path in session.json, or save sessions with 'Copy images into the session'")
    return None


def read_session(path):
    """-> (list of napari LayerData tuples, panel settings, problems)."""
    import tifffile

    sf = _session_file(path)
    if sf is None:
        raise SystemExit(f"{path} is not a saved session (no session.json)")
    folder = sf.parent
    m = json.loads(sf.read_text())
    out, problems = [], []
    for e in m["layers"]:
        kind = e["type"]
        meta = {k: e[k] for k in ("name", "visible", "opacity", "blending", "scale", "translate") if k in e}
        if kind == "image":
            data = _read_image(e, folder, problems)
            if data is None:
                continue
            meta.update(rgb=e.get("rgb", False), contrast_limits=e.get("contrast_limits"), gamma=e.get("gamma", 1.0))
            if e.get("source") and Path(e["source"]).exists():
                meta["metadata"] = {"cell_groups_source": e["source"], "cell_groups_reader": e.get("reader")}
            if not e.get("rgb"):
                meta["colormap"] = e.get("colormap", "gray")
            if e.get("multiscale"):
                meta["multiscale"] = isinstance(data, list)
        elif kind == "labels":
            f = folder / e["file"]
            if not f.exists():
                problems.append(f"{e['name']}: {f} missing; layer skipped")
                continue
            data = tifffile.imread(f)
        else:
            f = folder / e["file"]
            if not f.exists():
                problems.append(f"{e['name']}: {f} missing; layer skipped")
                continue
            d = json.loads(f.read_text())
            if kind == "shapes":
                data = [np.asarray(x) for x in d["data"]]
                meta.update(shape_type=d["shape_type"], edge_width=d["edge_width"])
                if data:
                    meta.update(edge_color=np.asarray(d["edge_color"]), face_color=np.asarray(d["face_color"]))
            else:
                data = np.asarray(d["data"]) if d["data"] else np.empty((0, len(e.get("scale", [0, 0]))))
                if len(data):
                    meta.update(face_color=np.asarray(d["face_color"]), size=np.asarray(d["size"]))
        if e.get("features") and kind != "image":
            fp = folder / e["features"]
            if fp.exists():
                feats = pd.read_csv(fp)
                for c in e.get("categorical", []):
                    if c in feats.columns:
                        col = feats[c]
                        if pd.api.types.is_numeric_dtype(col) and (col.dropna() == col.dropna().round()).all():
                            col = col.fillna(0).astype(int)
                        feats[c] = pd.Categorical(col)
                meta["features"] = feats
        out.append((data, meta, kind))
    return out, m.get("panel", {}), problems


def get_reader(path):
    """napari reader hook: drop a session folder or session.json onto napari."""
    if isinstance(path, (list, tuple)):
        if len(path) != 1:
            return None
        path = path[0]
    if _session_file(path) is None:
        return None

    def reader(p):
        p = p[0] if isinstance(p, (list, tuple)) else p
        layers, _, problems = read_session(p)
        for msg in problems:
            try:
                from napari.utils.notifications import show_warning

                show_warning(msg)
            except Exception:
                pass
        return layers

    return reader
