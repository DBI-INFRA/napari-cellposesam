"""Cell groups: the collapsible section of the cellpose widget for sorting segmented cells into groups.

Every button replaces a step that otherwise needs code in napari's console:
measuring the cells, assigning groups from polygons drawn on the image, training
and applying a classifier, clustering, and saving the results. The slow steps run in
a background thread, so napari stays responsive; messages appear in the log box.
"""
from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from qtpy.QtCore import QObject, Qt, QTimer, QUrl, Signal
from qtpy.QtGui import QColor, QDesktopServices, QFontDatabase, QIcon, QPixmap
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import _session
from . import classify_cells as cc

GROUP_COL = "MANUAL_CLUSTER_ID"  # the clusters plotter's group column


class _LogSignal(QObject):
    message = Signal(str)


class _QtLogHandler(logging.Handler):
    """Forwards classify_cells log messages (from any thread) to the log box."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.signal = _LogSignal()
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record):
        try:
            self.signal.message.emit(self.format(record))
        except RuntimeError:  # widget already closed
            pass


def _layer_array(layer):
    data = layer.data[0] if getattr(layer, "multiscale", False) else layer.data
    return np.asarray(data)


def _fix_status(layer):
    """napari-skimage-regionprops replaces get_status on labels layers with a function that
    breaks napari >= 0.5's status bar ('string indices must be integers'). Undo that."""
    if "get_status" in getattr(layer, "__dict__", {}):
        del layer.get_status


def _clean_name(name):
    name = re.sub(r"_cp_masks(_\d+)?$", "", name)
    name = re.sub(r"(_masks)$", "", name)
    return re.sub(r"[^\w.-]+", "_", name).strip("_") or "image"


def lock_row_heights(root):
    """Stop napari's dock from squashing rows below their natural height (which cuts the text off);
    the scroll area around the dock widget scrolls instead."""
    from qtpy.QtWidgets import QAbstractSpinBox, QCheckBox, QComboBox, QLineEdit, QPushButton

    for w in root.findChildren((QPushButton, QComboBox, QLineEdit, QAbstractSpinBox, QCheckBox)):
        h = w.sizeHint().height()
        if h > w.minimumHeight():
            w.setMinimumHeight(h)


def add_cell_groups_section(cellpose_widget, viewer=None, title="Cell groups: classify cells, save sessions"):
    """Add the Cell groups panel to the cellpose dock widget as a collapsible section (collapsed at start).

    The panel needs the napari viewer; it is built when the viewer is known (straight away when the
    widget is opened from napari's Plugins menu, else the first time the section is expanded)."""
    from superqt import QCollapsible

    section = QCollapsible(title)
    section.setCollapsedIcon("▶")
    section.setExpandedIcon("▼")
    section.setDuration(150)
    section.collapse(animate=False)
    state = {"panel": None}

    given_viewer = viewer

    def viewer():
        v = given_viewer
        if v is not None:
            return v
        try:
            v = cellpose_widget.viewer.value
        except Exception:
            pass
        if v is None:
            try:
                import napari

                v = napari.current_viewer()
            except Exception:
                v = None
        return v

    def build():
        if state["panel"] is not None:
            return True
        v = viewer()
        if v is None:
            return False
        panel = CellGroupsWidget(v)
        section.addWidget(panel)
        state["panel"] = panel
        return True

    def on_toggle(expanded):
        if expanded and not build():
            section.collapse(animate=False)
            try:
                from napari.utils.notifications import show_info

                show_info("Cell groups needs the napari viewer: dock this widget in napari first")
            except Exception:
                pass

    section.toggled.connect(on_toggle)
    build()
    cellpose_widget.native.layout().addWidget(section)
    cellpose_widget._cell_groups_section = section
    cellpose_widget._cell_groups = state
    return section


class CellGroupsWidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        # napari passes plugins a proxy that makes a new wrapper object on every attribute access;
        # use the viewer itself so layers keep one identity (session change tracking relies on it)
        self.viewer = getattr(napari_viewer, "__wrapped__", napari_viewer)
        self._bundle = None
        self._bundle_path = None
        self._worker = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        # ---- layers
        box = QGroupBox("Layers")
        form = QFormLayout(box)
        self.image_combo, self.masks_combo, self.regions_combo = QComboBox(), QComboBox(), QComboBox()
        self.image_combo.setToolTip("Intensity image the cells are measured on (RGB is fine; all channels are used)")
        self.masks_combo.setToolTip("Cellpose masks (Labels layer)")
        self.regions_combo.setToolTip("Shapes layer with one polygon per group, in group order")
        form.addRow("Image", self.image_combo)
        form.addRow("Masks", self.masks_combo)
        form.addRow("Regions", self.regions_combo)
        self.pixel_size = QDoubleSpinBox(decimals=4, minimum=0.0001, maximum=1000.0, value=1.0, singleStep=0.05)
        self.pixel_size.setSuffix(" µm/px")
        self.pixel_size.setToolTip("For sizes in µm. Keep the same value for training and classifying.")
        form.addRow("Pixel size", self.pixel_size)
        lay.addWidget(box)

        # ---- groups
        box = QGroupBox("Groups")
        g = QGridLayout(box)
        self.measure_btn = QPushButton("Measure cells")
        self.measure_btn.setToolTip("Size, shape and per-channel intensity of every cell, into the masks layer's "
                                    "table (for the clusters plotter). Keeps existing groups.")
        self.new_regions_btn = QPushButton("New regions layer")
        self.new_regions_btn.setToolTip("Adds a Shapes layer for drawing one polygon per group")
        self.assign_btn = QPushButton("Assign groups from regions")
        self.assign_btn.setToolTip("Each cell joins the polygon its centre falls in (1st polygon = group 1, ...; "
                                   "later polygons win where they overlap). Writes MANUAL_CLUSTER_ID.")
        self.refresh_btn = QPushButton("Refresh plot")
        self.refresh_btn.setToolTip("Makes the clusters plotter reload the masks layer's table")
        self.names_edit = QLineEdit()
        self.names_edit.setPlaceholderText("group names, e.g. 1=layer_a,2=layer_b,4=layer_d")
        self.names_edit.setToolTip("Names for group numbers. Give two numbers the same name to merge them. "
                                   "Used for training and reports.")
        g.addWidget(self.measure_btn, 0, 0)
        g.addWidget(self.new_regions_btn, 0, 1)
        g.addWidget(self.assign_btn, 1, 0)
        g.addWidget(self.refresh_btn, 1, 1)
        g.addWidget(self.names_edit, 2, 0, 1, 2)
        lay.addWidget(box)

        # ---- group legend
        box = QGroupBox("Group legend")
        v = QVBoxLayout(box)
        self.legend = QTableWidget(0, 5)
        self.legend.setHorizontalHeaderLabels(["", "Group", "Name", "Training", "Predicted"])
        self.legend.verticalHeader().setVisible(False)
        self.legend.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.legend.setSelectionMode(QAbstractItemView.SingleSelection)
        self.legend.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
                                    | QAbstractItemView.SelectedClicked)
        hh = self.legend.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Fixed)
        self.legend.setColumnWidth(0, 26)
        for c in (1, 3, 4):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.legend.setToolTip("Double-click a name to rename the group. Selecting a row makes it the group for new "
                               "points. Colours are those of the classes layer and the points; Training = cells used "
                               "for training (regions, plot gates and points), Predicted = cells in the classes layer.")
        self.add_group_btn = QPushButton("Add group")
        self.add_group_btn.setToolTip("Adds the next group number, e.g. for a cell type you will mark only with points")
        self.legend_hint = QLabel("no groups yet")
        self.legend_hint.setWordWrap(True)
        v.addWidget(self.legend)
        h = QHBoxLayout()
        h.addWidget(self.add_group_btn)
        h.addWidget(self.legend_hint, stretch=1)
        v.addLayout(h)
        lay.addWidget(box)
        self._legend_updating = False
        self._fit_legend_height()

        # ---- point examples
        box = QGroupBox("Point examples (single cells)")
        g = QGridLayout(box)
        self.points_btn = QPushButton("Mark cells with points")
        self.points_btn.setCheckable(True)
        self.points_btn.setToolTip("Click cells to mark them as the chosen group. Points add cells to training or "
                                   "override their region/plot group; group 0 leaves a cell out of training.")
        self.point_group_spin = QSpinBox(minimum=0, maximum=99, value=1)
        self.point_group_spin.setPrefix("group ")
        self.point_group_spin.setSpecialValueText("0: exclude")
        self.point_group_spin.setToolTip("Group given to the next points you add (0 = exclude the cell from training)")
        self.next_btn = QPushButton("Next uncertain cell ▶")
        self.next_btn.setToolTip("After training: centres the view on the least certain cell that has no group yet "
                                 "and presets its predicted group; click the cell to confirm, or change the group first")
        self.point_group_label = QLabel("")
        self.point_count_label = QLabel("no point examples")
        self.point_count_label.setWordWrap(True)
        g.addWidget(self.points_btn, 0, 0)
        g.addWidget(self.point_group_spin, 0, 1)
        g.addWidget(self.next_btn, 1, 0)
        g.addWidget(self.point_group_label, 1, 1)
        g.addWidget(self.point_count_label, 2, 0, 1, 2)
        lay.addWidget(box)

        # ---- output
        box = QGroupBox("Output folder")
        h = QHBoxLayout(box)
        self.out_edit = QLineEdit(str(Path.home() / "cell_groups"))
        browse = QPushButton("…")
        browse.setFixedWidth(32)
        browse.clicked.connect(self._browse_out)
        open_btn = QPushButton("Open")
        open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._out()))))
        h.addWidget(self.out_edit)
        h.addWidget(browse)
        h.addWidget(open_btn)
        lay.addWidget(box)

        # ---- classifier
        box = QGroupBox("Classifier")
        g = QGridLayout(box)
        self.train_btn = QPushButton("Train on groups")
        self.train_btn.setToolTip("Random forest on the cells in groups 1, 2, ... (group 0 is left out). "
                                  "Reports accuracy and which features separate the groups, and classifies this image.")
        self.load_btn = QPushButton("Load classifier…")
        self.apply_btn = QPushButton("Classify this image")
        self.folder_btn = QPushButton("Classify a folder…")
        self.folder_btn.setToolTip("Asks for a folder of images (<name>.tif) and a folder of masks "
                                   "(<name>_masks.tif); results go to the output folder")
        self.uncertain_spin = QDoubleSpinBox(decimals=2, minimum=0.0, maximum=1.0, value=0.6, singleStep=0.05)
        self.uncertain_spin.setPrefix("below ")
        self.uncertain_btn = QPushButton("Show uncertain cells")
        self.uncertain_btn.setToolTip("Cells whose predicted group has a probability below this value")
        self.model_label = QLabel("no classifier loaded")
        self.model_label.setWordWrap(True)
        self.pool_check = QCheckBox("Keep training data from other images")
        self.pool_check.setChecked(True)
        self.pool_check.setToolTip("On: 'Train on groups' adds this image's groups and points to the cells the loaded "
                                   "classifier was trained on from other images (this image's earlier cells are "
                                   "replaced). Off: train a new classifier on this image only.")
        g.addWidget(self.train_btn, 0, 0)
        g.addWidget(self.load_btn, 0, 1)
        g.addWidget(self.apply_btn, 1, 0)
        g.addWidget(self.folder_btn, 1, 1)
        g.addWidget(self.uncertain_btn, 2, 0)
        g.addWidget(self.uncertain_spin, 2, 1)
        g.addWidget(self.pool_check, 3, 0, 1, 2)
        g.addWidget(self.model_label, 4, 0, 1, 2)
        lay.addWidget(box)

        # ---- clustering
        box = QGroupBox("Clustering (no examples)")
        g = QGridLayout(box)
        self.method_combo = QComboBox()
        self.method_combo.addItems(["kmeans", "gmm"])
        self.method_combo.setToolTip("k-means, or Gaussian mixture")
        self.k_spin = QSpinBox(minimum=0, maximum=30, value=0)
        self.k_spin.setSpecialValueText("k: auto")
        self.k_spin.setPrefix("k = ")
        self.k_spin.setToolTip("auto = number of your groups if you have any, else the best silhouette")
        self.cluster_btn = QPushButton("Cluster cells")
        g.addWidget(self.method_combo, 0, 0)
        g.addWidget(self.k_spin, 0, 1)
        g.addWidget(self.cluster_btn, 1, 0, 1, 2)
        lay.addWidget(box)

        # ---- session
        box = QGroupBox("Session")
        g = QGridLayout(box)
        self.save_session_btn = QPushButton("Save session")
        self.save_session_btn.setToolTip("Saves every layer (masks, outlines, regions, tables, groups), display settings "
                                         "and this panel's settings to <output folder>/<name>_session. Images opened "
                                         "from a file are referenced, not copied.")
        self.open_session_btn = QPushButton("Open session…")
        self.open_session_btn.setToolTip("Reopens a saved session folder: layers, tables, panel settings, classifier. "
                                         "You can also drop the folder onto napari to reopen the layers.")
        self.autosave_check = QCheckBox("Autosave every")
        self.autosave_check.setToolTip("Saves the session in the background when something changed")
        self.autosave_min = QSpinBox(minimum=1, maximum=120, value=5)
        self.autosave_min.setSuffix(" min")
        self.copy_images_check = QCheckBox("Copy images into the session")
        self.copy_images_check.setToolTip("Off: images opened from a file are reopened from that file. "
                                          "On: they are also copied, so the session works if the originals move.")
        self.session_label = QLabel("not saved yet")
        self.session_label.setWordWrap(True)
        g.addWidget(self.save_session_btn, 0, 0)
        g.addWidget(self.open_session_btn, 0, 1)
        g.addWidget(self.autosave_check, 1, 0)
        g.addWidget(self.autosave_min, 1, 1)
        g.addWidget(self.copy_images_check, 2, 0, 1, 2)
        g.addWidget(self.session_label, 3, 0, 1, 2)
        lay.addWidget(box)

        # ---- export, progress and log
        self.export_btn = QPushButton("Save masks + table to output folder")
        self.export_btn.setToolTip("<name>_masks.tif and <name>_groups.csv, for the command-line script "
                                   "and your records")
        lay.addWidget(self.export_btn)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setTextVisible(False)
        self.busy.setMaximumHeight(8)
        self.busy.hide()
        lay.addWidget(self.busy)
        self.log_box = QPlainTextEdit(readOnly=True)
        self.log_box.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.log_box.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.log_box.setMinimumHeight(160)
        lay.addWidget(self.log_box, stretch=1)

        self._log_handler = _QtLogHandler()
        self._log_handler.signal.message.connect(self._log)
        cc.log.addHandler(self._log_handler)
        # remove the handler when the widget goes, so the module logger doesn't keep it alive
        self.destroyed.connect(lambda *_, h=self._log_handler: cc.log.removeHandler(h))
        cc.log.setLevel(logging.INFO)
        cc.log.propagate = False

        self.measure_btn.clicked.connect(self._measure)
        self.new_regions_btn.clicked.connect(self._new_regions)
        self.assign_btn.clicked.connect(self._assign)
        self.refresh_btn.clicked.connect(lambda: self._refresh_plot(self._masks()))
        self.train_btn.clicked.connect(self._train)
        self.load_btn.clicked.connect(self._load)
        self.apply_btn.clicked.connect(self._apply)
        self.folder_btn.clicked.connect(self._apply_folder)
        self.uncertain_btn.clicked.connect(self._uncertain)
        self.cluster_btn.clicked.connect(self._cluster)
        self.export_btn.clicked.connect(self._export)
        self.points_btn.toggled.connect(self._toggle_points)
        self.point_group_spin.valueChanged.connect(self._group_changed)
        self.names_edit.textChanged.connect(lambda *_: self._group_changed(self.point_group_spin.value()))
        self.next_btn.clicked.connect(self._next_uncertain)
        self.legend.itemChanged.connect(self._legend_edited)
        self.legend.itemSelectionChanged.connect(self._legend_selected)
        self.add_group_btn.clicked.connect(self._add_group)
        self.names_edit.textChanged.connect(lambda *_: self._refresh_legend())
        self._visited = set()  # cells shown by "Next uncertain cell" since the last training
        self.masks_combo.currentIndexChanged.connect(self._masks_changed)
        self.image_combo.currentIndexChanged.connect(self._default_out)
        self.save_session_btn.clicked.connect(lambda: self._save_session(auto=False))
        self.open_session_btn.clicked.connect(self._open_session)
        self.autosave_check.toggled.connect(self._autosave_toggled)
        self.autosave_min.valueChanged.connect(self._autosave_toggled)

        self._dirty = set()  # ids of layers changed since the last session save
        self._saving = False
        self._autosave_timer = QTimer(self)
        self._autosave_timer.timeout.connect(lambda: self._save_session(auto=True))
        self.viewer.layers.events.inserted.connect(self._watch_layer)
        for layer in self.viewer.layers:
            self._watch(layer)

        self.viewer.layers.events.inserted.connect(self._update_combos)
        self.viewer.layers.events.removed.connect(self._update_combos)
        self.viewer.layers.events.moved.connect(self._update_combos)
        self._update_combos()

        # keep the status-bar fix in place (the regionprops plugin re-applies its override on every run)
        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._fix_all_status)
        self._status_timer.timeout.connect(self._update_point_counts)
        self._status_timer.timeout.connect(self._refresh_legend)
        self._status_timer.start(2000)
        self._fix_all_status()

    # ------------------------------------------------------------------ helpers
    def _layers_of(self, kind):
        from napari import layers

        cls = {"image": layers.Image, "labels": layers.Labels, "shapes": layers.Shapes}[kind]
        return [l for l in self.viewer.layers if isinstance(l, cls)]

    def _update_combos(self, event=None):
        for combo, kind in ((self.image_combo, "image"), (self.masks_combo, "labels"), (self.regions_combo, "shapes")):
            current = combo.currentText()
            names = [l.name for l in self._layers_of(kind)]
            if kind == "labels":  # outlines and our own result layers are not masks
                names = [n for n in names if "_cp_outlines" not in n
                         and not n.endswith((" classes", " clusters", " uncertain"))]
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            if current in names:
                combo.setCurrentText(current)
            elif kind == "labels":  # default: the newest Cellpose masks layer
                cp = [n for n in names if "_cp_masks" in n or n.endswith("_masks")]
                if cp:
                    combo.setCurrentText(cp[-1])
            combo.blockSignals(False)
            if kind == "labels" and combo.currentText() != current:
                self._masks_changed()
        if self.masks_combo.currentText():
            self._match_image()

    def _masks_changed(self):
        self._match_image(prefer_name=True)
        if hasattr(self, "legend"):
            QTimer.singleShot(0, self._refresh_legend)
        self._default_out()

    def _default_out(self, *_):
        """Default output folder: 'cell_groups' next to the masks file, else next to the image file."""
        if self.out_edit.text() != str(Path.home() / "cell_groups"):
            return
        for layer in (self._masks(required=False), self._get(self.image_combo.currentText())):
            src = getattr(getattr(layer, "source", None), "path", None)
            if src:
                self.out_edit.setText(str(Path(src).parent / "cell_groups"))
                return

    def _match_image(self, prefer_name=False):
        """Pick the image that belongs to the masks: same shape, and the same name if there is one
        (masks 'x_cp_masks_000' -> image 'x'; the full RGB image before its split channels)."""
        m = self._masks(required=False)
        if m is None:
            return
        shape = tuple(_layer_array(m).shape)
        stem = _clean_name(m.name)

        def fits(layer):
            s = tuple(np.shape(layer.data[0] if layer.multiscale else layer.data))
            return s == shape or s[:-1] == shape or s[1:] == shape

        fitting = [l for l in self._layers_of("image") if fits(l)]
        named = [l for l in fitting if _clean_name(l.name) == stem] or \
                [l for l in fitting if stem.startswith(_clean_name(l.name)) or _clean_name(l.name).startswith(stem)]
        named.sort(key=lambda l: (not getattr(l, "rgb", False), len(l.name)))
        cur = self._get(self.image_combo.currentText())
        if named and (prefer_name or cur is None or not fits(cur)):
            self.image_combo.setCurrentText(named[0].name)
        elif fitting and (cur is None or not fits(cur)):
            self.image_combo.setCurrentText(fitting[0].name)

    def _get(self, name):
        return self.viewer.layers[name] if name and name in self.viewer.layers else None

    def _masks(self, required=True):
        layer = self._get(self.masks_combo.currentText())
        if layer is None and required:
            raise SystemExit("choose the masks layer (a Labels layer) first")
        return layer

    def _image(self):
        layer = self._get(self.image_combo.currentText())
        if layer is None:
            raise SystemExit("choose the image layer the cells are measured on")
        return layer

    def _out(self):
        return Path(self.out_edit.text()).expanduser()

    def _stem(self):
        return _clean_name(self._masks().name)

    def _names(self):
        return cc.parse_names(self.names_edit.text().strip())

    def _browse_out(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", str(self._out()))
        if d:
            self.out_edit.setText(d)

    def _log(self, text):
        self.log_box.appendPlainText(text)
        self.log_box.verticalScrollBar().setValue(self.log_box.verticalScrollBar().maximum())

    def _error(self, err):
        msg = str(err) if isinstance(err, SystemExit) else f"{type(err).__name__}: {err}"
        self._log(f"ERROR: {msg}")
        try:
            from napari.utils.notifications import show_error

            show_error(msg)
        except Exception:
            pass

    def _fix_all_status(self):
        for layer in self._layers_of("labels"):
            _fix_status(layer)

    def _buttons(self, enabled):
        for b in (self.measure_btn, self.assign_btn, self.train_btn, self.apply_btn, self.folder_btn,
                  self.cluster_btn, self.export_btn, self.load_btn, self.uncertain_btn, self.next_btn,
                  self.save_session_btn, self.open_session_btn):
            b.setEnabled(enabled)
        self.busy.setVisible(not enabled)

    def _run(self, title, func, done):
        """Run func() in a background thread, then done(result) in the GUI thread."""
        from napari.qt.threading import create_worker

        self._log(f"--- {title}")
        self._buttons(False)

        def finished_ok(result):
            try:
                done(result)
            except BaseException as e:  # noqa: BLE001
                self._error(e)

        def failed(e):
            self._error(e)

        def wrapped():
            try:
                return ("ok", func())
            except SystemExit as e:  # the script's user-facing errors
                return ("error", e)

        def returned(res):
            status, value = res
            (finished_ok if status == "ok" else failed)(value)

        worker = create_worker(wrapped)
        worker.returned.connect(returned)
        worker.errored.connect(failed)
        worker.finished.connect(lambda: self._buttons(True))
        self._worker = worker
        worker.start()

    def _guard(self, func):
        """Call func(); show SystemExit/other errors in the log instead of a traceback."""
        try:
            return func()
        except BaseException as e:  # noqa: BLE001
            self._error(e)

    def _arrays(self):
        """(masks array, image array) copied for the worker thread."""
        masks, image = self._masks(), self._image()
        lab = _layer_array(masks).astype(np.int32)
        img = _layer_array(image)
        cc.intensity_channels_last(img, lab.shape)  # raises a clear error if shapes differ
        return lab, img

    def _set_features(self, masks, table, extra=None):
        """Put a measurement table into the masks layer, keeping its group columns."""
        new = table.drop(columns=[c for c in table.columns if c.startswith("centroid")]).copy()
        old = masks.features
        keep = [c for c in old.columns if c not in new.columns and c != "index"] if "label" in old.columns else []
        if keep:
            new = new.merge(old[["label"] + keep], on="label", how="left")
        if extra is not None:
            new = new.drop(columns=[c for c in extra.columns if c != "label" and c in new.columns])
            new = new.merge(extra, on="label", how="left")
        if GROUP_COL in new.columns:
            new[GROUP_COL] = pd.Categorical(new[GROUP_COL].fillna(0).astype(int))
        else:
            new[GROUP_COL] = pd.Categorical(np.zeros(len(new), int))
        masks.features = new.reset_index(drop=True)
        _fix_status(masks)

    def _refresh_plot(self, masks=None):
        """Make the clusters plotter reload the masks layer's table: reselect the layer and re-apply Hue."""
        if masks is None:
            return
        sel = self.viewer.layers.selection
        sel.clear()
        sel.add(masks)
        sel.active = masks
        for w in self._plotters():
            try:
                hue = w.hue_axis
                box = getattr(getattr(w, "control_widget", None), "hue_box", None)
                options = [box.itemText(i) for i in range(box.count())] if box is not None else []
                other = next((o for o in options if o != hue), None)
                if other is not None and hue:  # re-applying Hue makes the plotter recolour
                    w.hue_axis = other
                    w.hue_axis = hue
                elif hasattr(w, "_replot"):
                    w._replot()
            except Exception:  # plotter internals differ between versions; reselecting is enough there
                pass

    def _add_labels(self, data, name, like):
        if name in self.viewer.layers:
            layer = self.viewer.layers[name]
            layer.data = data
        else:
            layer = self.viewer.add_labels(data, name=name, scale=like.scale, translate=like.translate,
                                           opacity=0.6)
        _fix_status(layer)
        return layer

    # ------------------------------------------------------------------ actions
    def _measure(self):
        def start():
            lab, img = self._arrays()
            masks, px = self._masks(), self.pixel_size.value()

            def done(table):
                self._set_features(masks, table)
                cc.log.info("measured %d cells; their table is in the masks layer (for the clusters plotter)", len(table))
                self._refresh_plot(masks)

            self._run("Measure cells", lambda: cc.measure(lab, img, px), done)

        self._guard(start)

    def _new_regions(self):
        def go():
            masks = self._masks()
            layer = self.viewer.add_shapes(name="regions", scale=masks.scale, translate=masks.translate,
                                           face_color="transparent", edge_color="yellow", edge_width=3,
                                           ndim=masks.ndim)
            layer.mode = "add_polygon"
            self.regions_combo.setCurrentText(layer.name)
            self._log(f"--- Draw one polygon per group on '{layer.name}', in group order "
                      "(click the corners; double-click or Esc to close a polygon). Then 'Assign groups from regions'.")

        self._guard(go)

    def _assign(self):
        def start():
            from skimage.measure import regionprops_table

            masks = self._masks()
            regions = self._get(self.regions_combo.currentText())
            if regions is None or len(regions.data) == 0:
                raise SystemExit("choose a Shapes layer with at least one polygon in 'Regions'")
            lab = _layer_array(masks).astype(np.int32)
            shape_masks = regions.to_masks(mask_shape=lab.shape)
            kinds = list(regions.shape_type)
            need_measure = "label" not in masks.features.columns or len(masks.features) == 0
            img = self._arrays()[1] if need_measure else None
            px = self.pixel_size.value()

            def work():
                table = cc.measure(lab, img, px) if need_measure else None
                t = pd.DataFrame(regionprops_table(lab, properties=["label", "centroid"]))
                cols = [c for c in t.columns if c.startswith("centroid")]
                pos = np.clip(np.rint(t[cols].to_numpy()).astype(int), 0, np.array(lab.shape) - 1)
                inside = [np.asarray(sm)[tuple(pos.T)] for sm in shape_masks]
                group = np.zeros(len(t), int)
                for k, m in enumerate(inside, start=1):
                    group[m] = k
                diag = [(k, kind, int(m.sum()), int(sum((m & n).sum() for n in inside[k:])))
                        for k, (kind, m) in enumerate(zip(kinds, inside), start=1)]
                return table, pd.DataFrame({"label": t["label"], GROUP_COL: group}), diag

            def done(res):
                table, groups, diag = res
                if table is not None:
                    self._set_features(masks, table)
                f = masks.features.drop(columns=[GROUP_COL], errors="ignore").merge(groups, on="label", how="left")
                f[GROUP_COL] = pd.Categorical(f[GROUP_COL].fillna(0).astype(int))
                masks.features = f
                _fix_status(masks)
                names = self._names() or {}
                counts = f[GROUP_COL].astype(int).value_counts().sort_index()
                cc.log.info("cells per group:\n%s", "\n".join(
                    f"  {g:>3} {names.get(str(g), 'no group' if g == 0 else ''):<14} {n}" for g, n in counts.items()))
                for k, kind, n, taken in diag:
                    if n == 0:
                        cc.log.warning("polygon %d (%s) contains no cell centres", k, kind)
                    elif taken == n:
                        cc.log.warning("polygon %d: all %d of its cells are inside later polygons, so group %d is "
                                       "empty (later polygons win where they overlap)", k, n, k)
                if regions.visible:
                    regions.visible = False
                    cc.log.info("hid '%s' so the cells are visible; tick its eye to edit the polygons", regions.name)
                self._refresh_plot(masks)
                cc.log.info("in the clusters plotter set Hue to MANUAL_CLUSTER_ID and click its eye icon "
                            "to colour the cells")

            self._run("Assign groups from regions", work, done)

        self._guard(start)

    def _groups_table(self, masks, required=True, report=False):
        """Training examples: each cell's region/plot group (MANUAL_CLUSTER_ID), then point examples on top
        (a point adds a cell, changes its group, or with group 0 leaves it out). Also writes the result to
        the masks table as 'training_group'."""
        f = masks.features
        res = self._combined_groups(masks)
        if res is None:
            if required:
                raise SystemExit("measure the cells first ('Measure cells')")
            return None
        base, combined, pts, n_bg, conflicts = res
        if report:
            if len(pts):
                b = base[pts["label"].to_numpy()].to_numpy()
                gp = pts["group"].to_numpy()
                cc.log.info("training cells: %d from regions/plot groups; points: %d added, %d changed group, "
                            "%d excluded", int((base > 0).sum()), int(((b == 0) & (gp > 0)).sum()),
                            int(((b > 0) & (gp > 0) & (b != gp)).sum()), int((gp == 0).sum()))
            if n_bg:
                cc.log.warning("%d point(s) are not on a cell and were ignored", n_bg)
            if conflicts:
                cc.log.warning("%d cell(s) have points of different groups; the last point added counts", conflicts)
        f = f.copy()
        f["training_group"] = pd.Categorical(combined.reindex(f["label"].astype(int).to_numpy()).fillna(0).astype(int).to_numpy())
        masks.features = f
        _fix_status(masks)
        if (combined <= 0).all():
            if required:
                raise SystemExit("no groups yet: assign groups from regions, select cells in the clusters plotter, "
                                 "or mark cells with points")
            return None
        t = pd.DataFrame({"label": combined.index, "training_group": combined.to_numpy()})
        return cc.read_class_table(t, "training_group", ["0"], self._names())

    def _combined_groups(self, masks):
        """(region/plot groups, combined training groups, point table, points off cells, conflicts) per cell
        label, without changing anything; None before the cells are measured."""
        f = masks.features
        if "label" not in f.columns:
            return None
        base = pd.Series(0, index=f["label"].astype(int).to_numpy())
        if GROUP_COL in f.columns:
            base[:] = f[GROUP_COL].astype(int).to_numpy()
        pts, n_bg, conflicts = self._point_groups(masks)
        combined = base.copy()
        if len(pts):
            pts = pts[pts["label"].isin(combined.index)]
            combined[pts["label"].to_numpy()] = pts["group"].to_numpy()
        return base, combined, pts, n_bg, conflicts

    # ------------------------------------------------------------------ group legend
    def _trained_names(self):
        """Group names the loaded classifier was trained with (renaming takes effect at the next training)."""
        if self._bundle is not None and self._bundle.get("group_names") is not None:
            try:
                return cc.parse_names(self._bundle["group_names"]) or {}
            except SystemExit:
                return {}
        try:
            return self._names() or {}
        except SystemExit:
            return {}

    def _legend_rows(self):
        """[(group, name, training cells, predicted cells)] for every group number in use."""
        try:
            names = self._names() or {}
        except SystemExit:  # names box being edited into something unparseable
            return None
        groups = {int(k) for k in names if str(k).isdigit() and int(k) > 0}
        train, pred = {}, {}
        masks = self._masks(required=False)
        if masks is not None:
            res = self._combined_groups(masks)
            if res is not None:
                combined = res[1]
                train = combined[combined > 0].value_counts().to_dict()
                groups |= set(train)
            layer = self._examples_layer(create=False)
            if layer is not None and "group" in layer.features.columns:
                groups |= {int(g) for g in layer.features["group"].fillna(0).astype(int) if g > 0}
            f = masks.features
            if self._bundle is not None and "predicted_class" in f.columns:
                order = cc.class_names(self._bundle)
                trained = self._trained_names()
                by_name = {}
                for code, n in f["predicted_class"].astype(int).value_counts().items():
                    if 0 < code <= len(order):
                        by_name[str(order[code - 1])] = int(n)
                for name in by_name:  # groups the classifier predicts, as numbers
                    nums = [int(k) for k, v in trained.items() if v == name and str(k).isdigit()]
                    if not nums and name.isdigit():
                        nums = [int(name)]
                    groups |= set(nums)
                for g in groups:
                    pred[g] = by_name.get(trained.get(str(g), str(g)), 0)
        return [(g, names.get(str(g), ""), int(train.get(g, 0)), pred.get(g)) for g in sorted(groups)]

    def _qcolor(self, c):
        if isinstance(c, str):
            return QColor(c)
        c = np.asarray(c, dtype=float)
        return QColor.fromRgbF(*[float(x) for x in c[:3]], float(c[3]) if len(c) > 3 else 1.0)

    def _fit_legend_height(self):
        rows = min(max(self.legend.rowCount(), 1), 8)
        h = self.legend.horizontalHeader().height() + rows * self.legend.verticalHeader().defaultSectionSize() + 4
        self.legend.setFixedHeight(h)

    def _refresh_legend(self):
        editing = None
        if self.legend.state() == QAbstractItemView.EditingState:
            editing = (self.legend.currentRow(), self.legend.currentColumn())  # leave that cell alone
        try:
            rows = self._legend_rows()
        except Exception:
            return
        if rows is None:
            return
        if editing is not None and self.legend.rowCount() != len(rows):
            return  # rows would move under the name being typed; update after editing
        self._legend_updating = True
        try:
            if self.legend.rowCount() != len(rows):
                self.legend.setRowCount(len(rows))
            fixed = Qt.ItemIsEnabled | Qt.ItemIsSelectable
            for i, (g, name, ntrain, npred) in enumerate(rows):
                vals = ["", str(g), name, str(ntrain), "" if npred is None else str(npred)]
                for c, text in enumerate(vals):
                    if editing == (i, c):
                        continue
                    item = self.legend.item(i, c)
                    if item is None:
                        item = QTableWidgetItem()
                        item.setFlags(fixed | Qt.ItemIsEditable if c == 2 else fixed)
                        if c in (1, 3, 4):
                            item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                        self.legend.setItem(i, c, item)
                    if item.text() != text:
                        item.setText(text)
                sw = self.legend.item(i, 0)
                col = self._qcolor(self._group_color(g))
                if sw.data(Qt.UserRole) != col.name():  # a colour icon stays visible when the row is selected
                    pm = QPixmap(14, 14)
                    pm.fill(col)
                    sw.setIcon(QIcon(pm))
                    sw.setData(Qt.UserRole, col.name())
                sw.setToolTip(col.name())
            changed = False
            if self._bundle is not None and self._bundle.get("group_names") is not None:
                trained = self._trained_names()
                changed = any(trained.get(str(g), str(g)) != (name or str(g)) for g, name, *_ in rows)
            self.legend_hint.setText(
                "no groups yet: assign regions, gate in the plot, mark points or click Add group" if not rows else
                "names changed since training: train again to use them in the classes layer and reports" if changed
                else "double-click a name to rename; select a row to mark points as that group")
        finally:
            self._legend_updating = False
        self._fit_legend_height()

    def _legend_edited(self, item):
        if self._legend_updating or item.column() != 2:
            return
        g = self.legend.item(item.row(), 1)
        if g is None:
            return
        new = re.sub(r"[,=]", "_", item.text().strip())  # the names box uses ',' and '='
        names = dict(self._names() or {})
        if new:
            names[g.text()] = new
        else:
            names.pop(g.text(), None)
        text = ",".join(f"{k}={v}" for k, v in sorted(names.items(), key=lambda kv: (not kv[0].isdigit(),
                                                                                      int(kv[0]) if kv[0].isdigit() else 0, kv[0])))
        self.names_edit.setText(text)

    def _legend_selected(self):
        rows = self.legend.selectionModel().selectedRows()
        if rows:
            g = self.legend.item(rows[0].row(), 1)
            if g is not None and g.text().isdigit():
                self.point_group_spin.setValue(int(g.text()))

    def _add_group(self):
        def go():
            rows = self._legend_rows() or []
            k = max([g for g, *_ in rows] + [0]) + 1
            names = dict(self._names() or {})
            names[str(k)] = f"group{k}"
            self.names_edit.setText(",".join(f"{a}={b}" for a, b in sorted(
                names.items(), key=lambda kv: (not kv[0].isdigit(), int(kv[0]) if kv[0].isdigit() else 0, kv[0]))))
            self._refresh_legend()
            for i in range(self.legend.rowCount()):
                if self.legend.item(i, 1) and self.legend.item(i, 1).text() == str(k):
                    self.legend.selectRow(i)
                    self.legend.editItem(self.legend.item(i, 2))
            self.point_group_spin.setValue(k)
            self._log(f"--- added group {k}: type its name, then mark its cells with points or a polygon")

        self._guard(go)

    # ------------------------------------------------------------------ point examples
    def _examples_name(self, masks):
        return f"{masks.name} examples"

    def _examples_layer(self, create=False):
        masks = self._masks(required=create)
        if masks is None:
            return None
        name = self._examples_name(masks)
        if name in self.viewer.layers:
            return self.viewer.layers[name]
        if not create:
            return None
        layer = self.viewer.add_points(
            np.empty((0, masks.ndim)), ndim=masks.ndim, name=name, scale=masks.scale, translate=masks.translate,
            size=10, border_color="white", border_width=0.15,
            features=pd.DataFrame({"group": pd.Series([], dtype=int)}))
        return layer

    def _point_groups(self, masks):
        """(table of label -> group for the points, points not on a cell, cells with conflicting points)."""
        layer = self._examples_layer(create=False)
        empty = pd.DataFrame({"label": pd.Series([], dtype=int), "group": pd.Series([], dtype=int)})
        if layer is None or len(layer.data) == 0:
            return empty, 0, 0
        lab = _layer_array(masks)
        coords = np.array([masks.world_to_data(layer.data_to_world(pt)) for pt in np.asarray(layer.data)])
        idx = np.rint(coords).astype(int)
        inside = np.all((idx >= 0) & (idx < np.array(lab.shape)), axis=1)
        ids = np.zeros(len(idx), int)
        ids[inside] = lab[tuple(idx[inside].T)]
        groups = (layer.features["group"].fillna(0).astype(int).to_numpy() if "group" in layer.features.columns
                  else np.zeros(len(ids), int))
        t = pd.DataFrame({"label": ids, "group": groups})
        n_bg = int((t["label"] == 0).sum())
        t = t[t["label"] > 0]
        conflicts = int((t.groupby("label")["group"].nunique() > 1).sum())
        return t.drop_duplicates("label", keep="last").reset_index(drop=True), n_bg, conflicts

    def _group_color(self, k):
        """The colour group k has in the classes layer (after training), else a fixed palette colour."""
        if k == 0:
            return "#9e9e9e"
        masks = self._masks(required=False)
        name = self._trained_names().get(str(k), str(k))
        if masks is not None and self._bundle is not None:
            classes = self._get(f"{masks.name} classes")
            order = cc.class_names(self._bundle)
            if classes is not None and name in order:
                try:
                    return np.asarray(classes.get_color(order.index(name) + 1))
                except Exception:
                    pass
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
                   "#bcbd22", "#17becf"]
        return palette[(k - 1) % len(palette)]

    def _group_changed(self, k):
        name = (self._names() or {}).get(str(k), "")
        self.point_group_label.setText("excluded from training" if k == 0 else (f"= {name}" if name else ""))
        layer = self._examples_layer(create=False)
        if layer is not None:
            layer.selected_data = set()  # so the new defaults don't recolour or regroup selected points
            layer.feature_defaults = {"group": int(k)}
            layer.current_face_color = self._group_color(k)

    def _toggle_points(self, checked):
        def go():
            if not checked:
                layer = self._examples_layer(create=False)
                if layer is not None:
                    layer.mode = "pan_zoom"
                return
            layer = self._examples_layer(create=True)
            sel = self.viewer.layers.selection
            sel.clear()
            sel.add(layer)
            sel.active = layer
            layer.visible = True
            self._group_changed(self.point_group_spin.value())
            layer.mode = "add"
            self._log(f"--- Click cells to mark them as group {self.point_group_spin.value()} on '{layer.name}'. "
                      "Change the group number to mark other groups; 0 leaves a cell out of training. "
                      "To delete a point, select it (select mode) and press Delete.")

        self._guard(go)

    def _recolor_points(self):
        layer = self._examples_layer(create=False)
        if layer is None or len(layer.data) == 0 or "group" not in layer.features.columns:
            return
        cols = [self._group_color(int(k)) for k in layer.features["group"].fillna(0).astype(int)]
        from napari.utils.colormaps.standardize_color import transform_color

        layer.face_color = np.vstack([transform_color(c)[0] if isinstance(c, str) else np.asarray(c)[:4]
                                      for c in cols])

    def _update_point_counts(self):
        layer = self._examples_layer(create=False)
        if layer is None or len(layer.data) == 0 or "group" not in layer.features.columns:
            self.point_count_label.setText("no point examples")
            return
        counts = layer.features["group"].fillna(0).astype(int).value_counts().sort_index()
        names = self._names() or {}
        self.point_count_label.setText("points: " + ", ".join(
            f"{'excluded' if g == 0 else names.get(str(g), f'group {g}')} {n}" for g, n in counts.items()))

    def _next_uncertain(self):
        def go():
            masks = self._masks()
            f = masks.features
            if "probability" not in f.columns or "predicted_class" not in f.columns:
                raise SystemExit("train or classify first; then this steps through the least certain cells")
            self._groups_table(masks, required=False)
            f = masks.features
            done = set(f.loc[f["training_group"].astype(int) != 0, "label"].astype(int))
            pts, _, _ = self._point_groups(masks)
            done |= set(pts["label"].astype(int))
            cand = f[~f["label"].astype(int).isin(done | self._visited)].sort_values("probability")
            if cand.empty:
                raise SystemExit("no unlabelled cells left to review (retrain to start a new round)")
            row = cand.iloc[0]
            label = int(row["label"])
            self._visited.add(label)
            lab = _layer_array(masks)
            centre = np.argwhere(lab == label).mean(axis=0)
            world = np.asarray(masks.data_to_world(centre))
            cam = self.viewer.camera
            if len(world) > 2:  # 3D stack shown as slices: go to the cell's slice
                for axis in range(len(world) - 2):
                    self.viewer.dims.set_point(axis, float(world[axis]))
            cam.center = tuple(float(c) for c in world[-2:])
            min_zoom = 3.0 / float(min(masks.scale[-2:]))
            if cam.zoom < min_zoom:
                cam.zoom = min_zoom
            # preset the group to the predicted one: click to confirm, or change the number first
            pred_name, prob = None, float(row["probability"])
            if self._bundle is not None:
                order = cc.class_names(self._bundle)
                code = int(row["predicted_class"])
                pred_name = order[code - 1] if 0 < code <= len(order) else None
            group = None
            if pred_name is not None:
                names = self._names() or {}
                inv = [int(k) for k, v in names.items() if v == pred_name and k.isdigit()]
                group = inv[0] if inv else (int(pred_name) if str(pred_name).isdigit() else None)
            if not self.points_btn.isChecked():
                self.points_btn.setChecked(True)
            if group is not None:
                self.point_group_spin.setValue(group)
            self._log(f"cell {label} (centred): predicted {pred_name} with probability {prob:.2f}; "
                      f"{len(cand) - 1} unlabelled cells left. Click it to "
                      f"{'confirm group ' + str(group) if group is not None else 'mark it'}, change the group "
                      "number first if the prediction is wrong, or press the button again to skip.")

        self._guard(go)

    def _show_result(self, masks, result, class_map, kind):
        """Add the class/cluster map as a layer and the result as columns of the masks table."""
        QTimer.singleShot(0, self._refresh_legend)
        col = "predicted_class" if kind == "class" else "cluster"
        classes = list(dict.fromkeys(sorted(result[kind].unique())))
        code = {c: i + 1 for i, c in enumerate(classes)}
        extra = pd.DataFrame({"label": result["label"], col: result[kind].map(code).astype(int)})
        if kind == "class":
            extra["probability"] = result["probability"].to_numpy()
        f = masks.features
        if "label" in f.columns:
            f = f.drop(columns=[c for c in extra.columns if c != "label" and c in f.columns]).merge(extra, on="label", how="left")
            f[col] = pd.Categorical(f[col].fillna(0).astype(int))
            masks.features = f
            _fix_status(masks)
        name = f"{masks.name} {'classes' if kind == 'class' else 'clusters'}"
        self._add_labels(class_map, name, masks)
        cc.log.info("layer '%s' / column '%s': %s", name, col,
                    ", ".join(f"{v} = {c}" for c, v in code.items()))
        self._refresh_plot(masks)

    def _train(self):
        def start():
            masks = self._masks()
            ex = self._groups_table(masks, report=True)
            lab, img = self._arrays()
            px, out, stem = self.pixel_size.value(), self._out(), self._stem()

            previous = None
            if self.pool_check.isChecked() and self._bundle is not None:
                previous = self._bundle.get("training")
                if previous is None:
                    cc.log.info("the loaded classifier has no stored training data (trained before this version); "
                                "training on this image only")
            names_text = self.names_edit.text()

            def work():
                table = cc.measure(lab, img, px)
                bundle = cc.train_classifier(table, ex, out, lab.ndim, px, image=stem, previous=previous,
                                             group_names=names_text)
                result, class_map = cc.classify_and_save(bundle, table, lab, stem, out)
                return bundle, result, class_map

            def done(res):
                bundle, result, class_map = res
                self._bundle, self._bundle_path = bundle, out / "cell_classifier.joblib"
                self._model_text()
                self._show_result(masks, result, class_map, "class")
                self._visited = set()
                self._recolor_points()
                self._group_changed(self.point_group_spin.value())
                n_open = int(len(result) - len(ex))
                cc.log.info("reports in %s: confusion_matrix.csv, feature_separation.csv, top_features.png", out)
                cc.log.info("%d cells have no group yet: 'Next uncertain cell' shows the least certain first; "
                            "mark them with points and train again", n_open)

            self._run("Train classifier", work, done)

        self._guard(start)

    def _model_text(self):
        b = self._bundle
        text = (f"classifier: {self._bundle_path}\ngroups: {', '.join(map(str, cc.class_names(b)))}"
                f"; trained at {b['pixel_size']} µm/px")
        t = b.get("training")
        if t is not None and len(t):
            per = t["image"].astype(str).value_counts()
            text += f"\ntraining data: {len(t)} cells from {len(per)} image(s)"
            if len(per) > 1:
                text += " (" + ", ".join(f"{im} {n}" for im, n in per.sort_index().items()) + ")"
        self.model_label.setText(text)

    def _load(self):
        def go():
            path, _ = QFileDialog.getOpenFileName(self, "Load classifier", str(self._out()), "Classifier (*.joblib)")
            if not path:
                return
            from joblib import load

            self._bundle, self._bundle_path = load(path), Path(path)
            self._model_text()
            if self._bundle.get("group_names") and not self.names_edit.text().strip():
                self.names_edit.setText(self._bundle["group_names"])
                self._log(f"group names set from the classifier: {self._bundle['group_names']}")
            if abs(self._bundle["pixel_size"] - self.pixel_size.value()) > 1e-9:
                self.pixel_size.setValue(self._bundle["pixel_size"])
                self._log(f"pixel size set to {self._bundle['pixel_size']} µm/px, as in training")
            self._log(f"loaded {path}")

        self._guard(go)

    def _apply(self):
        def start():
            if self._bundle is None:
                raise SystemExit("train or load a classifier first")
            masks = self._masks()
            lab, img = self._arrays()
            if lab.ndim != self._bundle["ndim"]:
                raise SystemExit(f"these masks are {lab.ndim}D but the classifier was trained on {self._bundle['ndim']}D")
            bundle, px, out, stem = self._bundle, self.pixel_size.value(), self._out(), self._stem()
            if abs(px - bundle["pixel_size"]) > 1e-9:
                cc.log.warning("pixel size %s differs from training (%s); size features will not match",
                               px, bundle["pixel_size"])

            def work():
                return cc.classify_and_save(bundle, cc.measure(lab, img, px), lab, stem, out)

            def done(res):
                self._show_result(masks, *res, "class")
                self._visited = set()
                self._recolor_points()

            self._run("Classify this image", work, done)

        self._guard(start)

    def _apply_folder(self):
        def start():
            if self._bundle_path is None:
                raise SystemExit("train or load a classifier first")
            images = QFileDialog.getExistingDirectory(self, "Folder of images (<name>.tif)", str(self._out().parent))
            if not images:
                return
            masks = QFileDialog.getExistingDirectory(self, "Folder of masks (<name>_masks.tif)", images)
            if not masks:
                return
            ns = argparse.Namespace(model=str(self._bundle_path), images=images, masks=masks, out=str(self._out()),
                                    pixel_size=self.pixel_size.value())
            self._run("Classify a folder", lambda: cc.cmd_apply(ns), lambda _: None)

        self._guard(start)

    def _uncertain(self):
        def go():
            masks = self._masks()
            f = masks.features
            if "probability" not in f.columns:
                raise SystemExit("classify the image first")
            lab = _layer_array(masks).astype(np.int32)
            thr = self.uncertain_spin.value()
            low = f.loc[f["probability"] < thr, "label"].astype(int).to_numpy()
            keep = np.zeros(int(lab.max()) + 1, bool)
            keep[low[low <= lab.max()]] = True
            self._add_labels(np.where(keep[lab], lab, 0), f"{masks.name} uncertain", masks)
            self._log(f"--- {len(low)} of {len(f)} cells have probability below {thr:.2f} "
                      f"(layer '{masks.name} uncertain'; the table's 'probability' column has every cell)")

        self._guard(go)

    def _cluster(self):
        def start():
            masks = self._masks()
            manual = self._groups_table(masks, required=False, report=True)
            lab, img = self._arrays()
            px, out, stem = self.pixel_size.value(), self._out(), self._stem()
            method, k = self.method_combo.currentText(), self.k_spin.value() or None

            def work():
                return cc.cluster_cells(cc.measure(lab, img, px), lab, out, stem, manual, method, k)

            self._run("Cluster cells", work, lambda res: self._show_result(masks, *res, "cluster"))

        self._guard(start)

    def _export(self):
        def go():
            import tifffile

            masks, out, stem = self._masks(), self._out(), self._stem()
            out.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(out / f"{stem}_masks.tif", _layer_array(masks), compression="zlib")
            masks.features.to_csv(out / f"{stem}_groups.csv", index=False)
            self._log(f"--- saved {out / (stem + '_masks.tif')} and {out / (stem + '_groups.csv')}")

        self._guard(go)

    # ------------------------------------------------------------------ session
    def _watch_layer(self, event):
        self._watch(event.value)

    def _watch(self, layer):
        """Mark a layer as changed (to be rewritten at the next save) when its data or table changes."""
        self._dirty.add(id(layer))
        for name in ("data", "set_data", "paint", "features", "labels_update"):
            emitter = getattr(layer.events, name, None)
            if emitter is not None:
                emitter.connect(lambda e, lid=id(layer): self._dirty.add(lid))

    def _session_dir(self):
        m = self._masks(required=False)
        return self._out() / (f"{_clean_name(m.name)}_session" if m is not None else "session")

    def _panel_state(self):
        state = {"image": self.image_combo.currentText(), "masks": self.masks_combo.currentText(),
                 "regions": self.regions_combo.currentText(), "pixel_size": self.pixel_size.value(),
                 "group_names": self.names_edit.text(), "output_folder": self.out_edit.text(),
                 "classifier": str(self._bundle_path) if self._bundle_path else "",
                 "cluster_method": self.method_combo.currentText(), "k": self.k_spin.value(),
                 "uncertain_below": self.uncertain_spin.value(), "point_group": self.point_group_spin.value(),
                 "autosave": self.autosave_check.isChecked(), "autosave_min": self.autosave_min.value(),
                 "pool_training": self.pool_check.isChecked(),
                 "copy_images": self.copy_images_check.isChecked()}
        pw = self._plotter()
        if pw is not None:
            try:
                state["plotter"] = {"x": pw.x_axis, "y": pw.y_axis, "hue": pw.hue_axis}
            except Exception:
                pass
        return state

    def _plotter(self):
        return next(iter(self._plotters()), None)

    def _plotters(self):
        """Clusters-plotter widgets of this viewer (not of other open viewers)."""
        try:
            from napari_clusters_plotter import PlotterWidget
        except ImportError:
            return []
        out = []
        for w in QApplication.allWidgets():
            if isinstance(w, PlotterWidget):
                v = getattr(w, "viewer", None)
                if getattr(v, "__wrapped__", v) is self.viewer:
                    out.append(w)
        return out

    def _save_session(self, auto=False):
        if self._saving or (auto and self._worker is not None and not self.train_btn.isEnabled()):
            return
        if auto and not self._dirty:
            return
        if len(self.viewer.layers) == 0:
            if not auto:
                self._log("--- nothing to save: no layers")
            return
        folder = self._session_dir()
        try:
            manifest, writes, skipped = _session.snapshot(self.viewer, folder, None if not auto else set(self._dirty),
                                                          self.copy_images_check.isChecked(), self._panel_state())
        except BaseException as e:  # noqa: BLE001
            self._error(e)
            return
        dirty_before, self._dirty = self._dirty, set()
        self._saving = True

        def done(res):
            self._saving = False
            n, nbytes = res
            stamp = manifest["saved"][11:16]
            self.session_label.setText(f"{'autosaved' if auto else 'saved'} {stamp}: {folder}")
            if not auto:
                cc.log.info("saved %d layers to %s (%d files written, %.1f MB)", len(manifest["layers"]), folder, n,
                            nbytes / 1e6)
                if skipped:
                    cc.log.warning("not saved (layer type not supported): %s", ", ".join(skipped))

        def failed(e):
            self._saving = False
            self._dirty |= dirty_before
            self._error(e)

        if auto:
            from napari.qt.threading import create_worker

            w = create_worker(_session.write_snapshot, folder, manifest, writes)
            w.returned.connect(done)
            w.errored.connect(failed)
            self._autosave_worker = w
            w.start()
        else:
            def ok(res):
                done(res)

            self._run("Save session", lambda: _session.write_snapshot(folder, manifest, writes), ok)
            self._saving = False  # _run reports errors itself; the flag only guards autosave overlap

    def _autosave_toggled(self, *_):
        if self.autosave_check.isChecked():
            self._autosave_timer.start(int(self.autosave_min.value() * 60_000))
        else:
            self._autosave_timer.stop()

    def _open_session(self, folder=None):
        def go():
            path = folder or QFileDialog.getExistingDirectory(self, "Open a session folder (…_session)", str(self._out()))
            if not path:
                return
            layers, state, problems = _session.read_session(path)
            from napari.layers import Layer

            for data, meta, kind in layers:
                if meta["name"] in self.viewer.layers:
                    self.viewer.layers.remove(meta["name"])
                layer = self.viewer.add_layer(Layer.create(data, meta, kind))
                _fix_status(layer)
            for msg in problems:
                cc.log.warning(msg)
            self._apply_state(state)
            self._dirty.clear()
            self.session_label.setText(f"opened {path}")
            cc.log.info("opened session %s: %d layers", path, len(layers))

        self._guard(go)

    def _apply_state(self, s):
        if not s:
            return
        self._update_combos()
        if s.get("output_folder"):
            self.out_edit.setText(s["output_folder"])
        for combo, key in ((self.image_combo, "image"), (self.masks_combo, "masks"), (self.regions_combo, "regions")):
            if s.get(key):
                combo.setCurrentText(s[key])
        if s.get("image"):
            self.image_combo.setCurrentText(s["image"])
        self.pixel_size.setValue(s.get("pixel_size", self.pixel_size.value()))
        self.names_edit.setText(s.get("group_names", ""))
        self.method_combo.setCurrentText(s.get("cluster_method", "kmeans"))
        self.k_spin.setValue(s.get("k", 0))
        self.uncertain_spin.setValue(s.get("uncertain_below", 0.6))
        self.point_group_spin.setValue(s.get("point_group", 1))
        self.copy_images_check.setChecked(s.get("copy_images", False))
        self.pool_check.setChecked(s.get("pool_training", True))
        self.autosave_min.setValue(s.get("autosave_min", 5))
        self.autosave_check.setChecked(s.get("autosave", False))
        clf = s.get("classifier")
        if clf and Path(clf).exists():
            from joblib import load

            self._bundle, self._bundle_path = load(clf), Path(clf)
            self._model_text()
        elif clf:
            cc.log.warning("classifier %s not found; load it again with 'Load classifier…'", clf)
        masks = self._masks(required=False)
        if masks is not None:
            self._refresh_plot(masks)
            pw, ax = self._plotter(), s.get("plotter")
            if pw is not None and ax:
                for attr, key in (("x_axis", "x"), ("y_axis", "y"), ("hue_axis", "hue")):
                    try:
                        if ax.get(key):
                            setattr(pw, attr, ax[key])
                    except Exception:
                        pass

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_heights_locked", False):
            lock_row_heights(self)
            self._heights_locked = True

    def closeEvent(self, event):
        cc.log.removeHandler(self._log_handler)
        super().closeEvent(event)
