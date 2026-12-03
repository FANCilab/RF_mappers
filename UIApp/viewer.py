"""Middle and right of the RF-mapping app: the FOVs of a session and the RFs of the run selected.

Middle: mean images of the FOVs ticked, side by side (named with the hemisphere they were mapped as), and under them
their ROI masks, filtered (all, curated, significant, good): significant RFs coloured by RF centre (2D colour map), or
with "Azimuth only" / "Elevation only" by the azimuth or elevation of the RF centre (colour bar pinned in the view),
other ROIs gray. A click on either view selects a ROI.
Right, on the stimulus screen (azimuth > 0 contralateral: right-hemisphere FOVs mirrored, as in the saved plots):
the selected ROI's RF, its stRF (RF over delays, one trace per stimulus square, as the saved stRF figures), the
Gaussian coverage and the RF centres of the filtered ROIs;
then the selected ROI's trace as fit and the model prediction, rebuilt once per FOV and run in a thread.
Data are read with ONE through single_session_plots (load_fov_image, load_runs, chosen_rf, strf_traces,
model_traces).
"""
import threading
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from one.api import One
from pycolormap_2d import ColorMap2DBremm
from PySide6.QtCore import QEvent, QObject, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QHBoxLayout, QLabel, QPushButton, QSplitter, QVBoxLayout,
                               QWidget)
from scipy import ndimage

from single_session_plots import (AZIMUTH_LABEL, POSITION_COLORS, RF_MAP_COLORS, SUBFIELD_NAMES, chosen_rf,
                                  load_fov_image, load_runs, model_traces, strf_traces)

pg.setConfigOptions(imageAxisOrder="row-major", background="w", foreground="k", antialias=True)

GAP = 20  # pixels between FOV images side by side
SELECTED = (255, 40, 40, 255)  # outline of the selected ROI
GRAY = (150, 150, 150, 255)  # ROIs without a significant RF
BACKGROUND = (225, 225, 225, 255)  # ROIs hidden by the filter: shown faintly, not clickable
FILTERS = ("All ROIs", "Curated", "Significant", "Good")
RF_COLORS = pg.ColorMap(np.linspace(0, 1, 256), (RF_MAP_COLORS(np.linspace(0, 1, 256)) * 255).astype(np.uint8))
SCREEN_TITLES = ("RF", "stRF (RF over delays, one trace per square)", "Gaussian coverage", "RF centres")


class ColorBar(QWidget):
    """Colour scale drawn over the top right of an image view: it stays in place when the image is dragged or zoomed,
    and mouse clicks pass through it to the view."""

    def __init__(self, view):
        super().__init__(view)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.resize(118, 180)
        self.colors, self.limits, self.label = [], (0, 1), ""
        view.installEventFilter(self)  # follows the view's top right corner when it is resized
        self.hide()

    def set(self, colormap, limits, label):
        """colormap: a matplotlib colour map; limits: values at its bottom and top."""
        self.colors = [QColor(*(np.array(c[:3]) * 255).astype(int)) for c in colormap(np.linspace(0, 1, 64))]
        self.limits, self.label = limits, label
        self.place()
        self.show()
        self.raise_()
        self.update()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Resize:
            self.place()
        return False

    def place(self):
        self.move(self.parent().width() - self.width() - 10, 10)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(255, 255, 255, 215))
        painter.setPen(Qt.black)
        painter.drawText(QRect(6, 4, self.width() - 12, 18), Qt.AlignLeft, self.label)
        bar = QRect(10, 28, 16, self.height() - 40)
        gradient = QLinearGradient(0, bar.bottom(), 0, bar.top())
        for i, color in enumerate(self.colors):
            gradient.setColorAt(i / (len(self.colors) - 1), color)
        painter.fillRect(bar, gradient)
        painter.drawRect(bar)
        low, high = self.limits
        for fraction in (0, 0.25, 0.5, 0.75, 1):
            y = round(bar.bottom() - fraction * bar.height())
            painter.drawLine(bar.right(), y, bar.right() + 4, y)
            painter.drawText(bar.right() + 8, y + 5, f"{low + fraction * (high - low):.0f}")
        painter.end()


def fixed_plot(layout, row, title):
    """A plot of the right-hand stack: no mouse pan or zoom, no menu."""
    plot = layout.addPlot(row=row, col=0, title=title)
    plot.setMouseEnabled(x=False, y=False)
    plot.setMenuEnabled(False)
    plot.hideButtons()
    return plot


class Viewer(QObject):
    """The middle (self.middle) and right (self.right) panels; show() loads a session and a run."""

    traces_ready = Signal(object)  # (key, (times, traces, prediction) or error text), from the trace thread
    selection_changed = Signal()  # another ROI (or none) selected

    def __init__(self):
        super().__init__()
        self.one_root = self.one = self.session_path = self.selected = None
        self.fovs, self.runs, self.fov_boxes, self.fov_labels = {}, {}, {}, []
        self.traces, self.computing = {}, set()  # model traces per (session, FOV, revision)
        self.middle, self.right = self.middle_panel(), self.right_panel()
        self.traces_ready.connect(self.on_traces)
        self.show(None, None)

    # %% Layout
    def middle_panel(self):
        self.image_view, self.mean_image, self.top_outline = self.image_plot()
        self.roi_view, self.roi_layer, self.bottom_outline = self.image_plot()
        self.roi_view.setXLink(self.image_view)
        self.roi_view.setYLink(self.image_view)

        self.fov_row = QHBoxLayout()
        self.fov_row.addWidget(QLabel("FOVs:"))
        self.fov_row.addStretch()

        self.filters = QButtonGroup(exclusive=True)
        filter_row = QHBoxLayout()
        for name in FILTERS:
            box = QCheckBox(name, checked=name == "All ROIs")
            self.filters.addButton(box)
            filter_row.addWidget(box)
        filter_row.addStretch()
        self.filters.buttonClicked.connect(lambda _: self.apply_filter())
        # ROI colours: RF centre (2D colour map) unless one of these is ticked
        self.color_mode, self.position_boxes = "centre", {}
        for coordinate in ("azimuth", "elevation"):
            box = self.position_boxes[coordinate] = QCheckBox(f"{coordinate.capitalize()} only")
            box.clicked.connect(lambda on, coordinate=coordinate: self.on_position_box(coordinate, on))
            filter_row.addWidget(box)
        self.color_bar = ColorBar(self.roi_view)

        top, bottom = QWidget(), QWidget()
        layout = QVBoxLayout(top)
        layout.addLayout(self.fov_row)
        layout.addWidget(self.image_view)
        layout = QVBoxLayout(bottom)
        layout.addLayout(filter_row)
        layout.addWidget(self.roi_view)
        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(bottom)
        return split

    def image_plot(self):
        """Image view (y down, no axes) with an image and the selected-ROI outline on top; a click selects a ROI."""
        view = pg.PlotWidget()
        view.setAspectLocked(True)
        view.invertY(True)
        view.hideAxis("left")
        view.hideAxis("bottom")
        view.setMenuEnabled(False)
        image, outline = pg.ImageItem(), pg.ImageItem()
        view.addItem(image)
        view.addItem(outline)
        view.scene().sigMouseClicked.connect(lambda event: self.on_click(view, event))
        return view, image, outline

    def right_panel(self):
        self.roi_info = QLabel()  # the selected ROI, e.g. "FOV_00 ROI 83 (good RF)"
        self.roi_info.setAlignment(Qt.AlignCenter)
        font = QFont()
        font.setPointSize(13)
        font.setBold(True)
        self.roi_info.setFont(font)
        plots = pg.GraphicsLayoutWidget()
        self.screen_plots = []
        for row, title in enumerate(SCREEN_TITLES):
            plot = fixed_plot(plots, row, title)
            plot.setAspectLocked(True)
            plot.setLabel("left", "Elevation (deg)")
            self.screen_plots.append(plot)
        plot.setLabel("bottom", AZIMUTH_LABEL)
        self.rf_image, self.coverage, self.centre_map = pg.ImageItem(), pg.ImageItem(), pg.ImageItem()
        for row, image in ((0, self.rf_image), (2, self.coverage), (3, self.centre_map)):
            self.screen_plots[row].addItem(image)
        self.rf_image.setColorMap(RF_COLORS)
        self.coverage.setColorMap(pg.colormap.get("viridis"))
        self.rf_ellipse = pg.PlotDataItem(pen=pg.mkPen("k", width=1.5))
        self.screen_plots[0].addItem(self.rf_ellipse)
        # stRF: thin traces, thick traces (squares inside the ellipse), dotted ellipse; NaN separates the traces
        self.strf_thin = pg.PlotDataItem(pen=pg.mkPen("k", width=0.7), connect="finite")
        self.strf_thick = pg.PlotDataItem(pen=pg.mkPen("k", width=2.2), connect="finite")
        self.strf_ellipse = pg.PlotDataItem(pen=pg.mkPen("#1a9641", width=2, style=Qt.DotLine))
        for item in (self.strf_thin, self.strf_thick, self.strf_ellipse):
            self.screen_plots[1].addItem(item)
        self.other_centres = pg.ScatterPlotItem(size=6, pen="k", brush=pg.mkBrush(0, 0, 0, 0))
        self.good_centres = pg.ScatterPlotItem(size=6, pen="k", brush="k")
        self.selected_centre = pg.ScatterPlotItem(size=16, pen=pg.mkPen(SELECTED[:3], width=2.5),
                                                  brush=pg.mkBrush(0, 0, 0, 0))
        for item in (self.other_centres, self.good_centres, self.selected_centre):
            self.screen_plots[3].addItem(item)

        self.trace_plot = plots.addPlot(row=len(SCREEN_TITLES), col=0, title="Predicted trace")  # drag and zoom
        self.trace_plot.setLabel("left", "z-scored")
        self.trace_plot.setLabel("bottom", "Time (s)")
        self.trace_plot.addLegend(offset=(-5, 5))
        self.actual_trace = self.trace_plot.plot(pen=pg.mkPen((150, 150, 150), width=0.8), name="trace (as fit)")
        self.predicted_trace = self.trace_plot.plot(pen=pg.mkPen((0, 150, 60), width=1.2), name="model prediction")

        self.save_button = QPushButton("Save plots…")  # the app saves the ROI's and the overlay figures

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.addWidget(self.roi_info)
        layout.addWidget(plots)
        layout.addWidget(self.save_button)
        return panel

    # %% Loading a session and a run
    def show(self, one_root, session_path, revision=None, signal=None, reload=False):
        """Show the session at session_path (in one_root; None: nothing) with its run revision of signal (None: no
        run, only the FOVs). reload: the ONE root changed on disk (after a step), so its index is read again."""
        if one_root != self.one_root or reload:
            self.one_root = one_root
            index = one_root is not None and (Path(one_root) / "sessions.pqt").exists()
            self.one = One(one_root, mode="local") if index else None
        other_session = session_path != self.session_path
        self.session_path = session_path
        if other_session:
            self.selected, self.traces = None, {}
        if other_session or reload:
            self.fovs = self.load_fovs()
            for box in self.fov_boxes.values():
                self.fov_row.removeWidget(box)
                box.deleteLater()
            self.fov_boxes = {}
            for i, fov in enumerate(self.fovs):
                box = self.fov_boxes[fov] = QCheckBox(fov.split("/")[-1], checked=True)
                box.clicked.connect(lambda _, box=box: self.on_fov_box(box))
                self.fov_row.insertWidget(1 + i, box)
        if not self.fovs:
            self.clear()
            return

        runs = []
        if revision is not None:  # nothing of a run unless one is selected
            try:
                _, runs = load_runs(self.one, session_path, signal, revision)
            except FileNotFoundError:
                pass
        self.load_runs(runs)
        if self.selected is None or self.selected[0] not in self.fovs:
            self.selected = self.default_roi()
        self.show_fovs()

    def load_fovs(self):
        """Mean image (0-1), ROI pixels (roi, y, x) and curated ROIs of each FOV of the session."""
        if self.one is None or self.session_path is None:
            return {}
        try:
            collections = sorted(self.one.list_collections(self.session_path, collection="alf/FOV_??"))
        except Exception:  # session not in the ONE index
            return {}
        fovs = {}
        for fov in collections:
            image, rois = load_fov_image(self.one, self.session_path, fov)
            fovs[fov] = {"image": image, "pixels": rois["masks"].coords, "curated": rois["mpciROITypes"] == 1}
        return fovs

    def load_runs(self, runs):
        """Per ROI of each FOV: its neuron in the run (-1: not fitted), significant, good, Gaussian and colour; the
        screen spans the kept area of every FOV, and the RF-centre colours span the screen."""
        self.runs = {}
        for run in runs:
            n_rois = len(self.fovs[run["fov"]]["curated"])
            neuron = np.full(n_rois, -1)
            neuron[run["rf"]["mpciROIs"]] = np.arange(len(run["rf"]["mpciROIs"]))
            significant, good = np.zeros(n_rois, bool), np.zeros(n_rois, bool)
            significant[run["rf"]["mpciROIs"]], good[run["rf"]["mpciROIs"]] = run["significant"], run["good"]
            self.runs[run["fov"]] = {**run, "neuron": neuron, "roi_significant": significant, "roi_good": good,
                                     "roi_gauss": run["gauss"][neuron]}  # rows of ROIs not fitted are meaningless
        if not self.runs:
            self.coverage.clear()
            self.centre_map.clear()
            return
        edges = np.array([run["edges"] for run in self.runs.values()])
        self.edges = left, right, bottom, top = edges[:, 0].min(), edges[:, 1].max(), edges[:, 2].min(), edges[:, 3].max()
        self.screen_rect = QRectF(left, bottom, right - left, top - bottom)
        colormap = ColorMap2DBremm(range_x=(float(left), float(right)), range_y=(float(bottom), float(top)))
        for run in self.runs.values():
            # ROI colours per mode: RF centre on the 2D colour map; RF centre azimuth or elevation on POSITION_COLORS
            # across the screen, as the saved rfAzimuthOverlay / rfElevationOverlay
            run["colors"] = colors = {mode: np.tile(np.array(GRAY, np.uint8), (len(run["neuron"]), 1))
                                      for mode in ("centre", "azimuth", "elevation")}
            rois = np.flatnonzero(run["roi_significant"])
            x0, y0 = run["roi_gauss"][rois, 1], run["roi_gauss"][rois, 3]
            for roi, x, y in zip(rois, x0, y0):
                colors["centre"][roi, :3] = colormap(np.clip(x, left, right), np.clip(y, bottom, top))
            for mode, value, low, high in (("azimuth", x0, left, right), ("elevation", y0, bottom, top)):
                colors[mode][rois] = (POSITION_COLORS(np.clip((value - low) / (high - low), 0, 1)) * 255).astype(np.uint8)
        for plot in self.screen_plots:
            plot.setRange(xRange=(left, right), yRange=(bottom, top), padding=0)
        self.centre_map.setImage(colormap.get_cmap_data().transpose(1, 0, 2).astype(np.uint8), levels=(0, 255))
        self.centre_map.setRect(self.screen_rect)

    def default_roi(self):
        """The good RF (else the significant RF) with the highest peak/noise; else nothing."""
        best = None
        for fov, run in self.runs.items():
            for kind in ("good", "significant"):
                neurons = np.flatnonzero(run[kind])
                if neurons.size:
                    n = neurons[np.nanargmax(np.nan_to_num(run["rf"]["peakToNoise"][neurons], nan=-np.inf))]
                    score = (kind == "good", run["rf"]["peakToNoise"][n])
                    if best is None or score > best[0]:
                        best = score, (fov, int(run["rf"]["mpciROIs"][n]))
                    break
        return best[1] if best else None

    def clear(self):
        """Nothing shown: no session selected, or not converted."""
        self.color_bar.hide()
        self.runs, self.selected, self.shown_fovs, self.placement = {}, None, [], {}
        self.selection_changed.emit()
        self.labels, self.shown = np.full((1, 1), -1), np.zeros(0, bool)
        for item in (self.mean_image, self.roi_layer, self.top_outline, self.bottom_outline, self.coverage,
                     self.centre_map, self.rf_image):
            item.clear()
        for label in self.fov_labels:
            self.image_view.removeItem(label)
        self.fov_labels = []
        for item in (*self.roi_items(), self.other_centres, self.good_centres):
            item.setData([], [])
        self.roi_info.setText("")

    # %% Middle: mean images and ROI masks of the FOVs ticked
    def on_fov_box(self, box):
        if not any(b.isChecked() for b in self.fov_boxes.values()):
            box.setChecked(True)  # at least one FOV shown
            return
        self.show_fovs()

    def show_fovs(self):
        """Mean images and ROIs of the FOVs ticked, side by side; ROIs numbered across them (global index)."""
        self.shown_fovs = [fov for fov, box in self.fov_boxes.items() if box.isChecked()]
        shapes = [self.fovs[fov]["image"].shape for fov in self.shown_fovs]
        image = np.ones((max(h for h, _ in shapes), sum(w for _, w in shapes) + GAP * (len(shapes) - 1)))
        for label in self.fov_labels:
            self.image_view.removeItem(label)
        self.fov_labels, self.placement, pixels, owner_fov, owner_roi = [], {}, [], [], []
        x0 = offset = 0
        for fov, (h, w) in zip(self.shown_fovs, shapes):
            image[:h, x0:x0 + w] = self.fovs[fov]["image"]
            roi, y, x = self.fovs[fov]["pixels"]
            pixels.append(np.vstack([roi + offset, y, x + x0]))
            n_rois = len(self.fovs[fov]["curated"])
            owner_fov += [fov] * n_rois
            owner_roi.append(np.arange(n_rois))
            self.placement[fov] = x0, offset
            name = fov.split("/")[-1]
            if fov in self.runs:
                name += " " + self.runs[fov]["meta"]["stimulusCrop"]["hemisphere"]  # as mapped (meta.json)
            label = pg.TextItem(name, color="k", anchor=(0, 1))
            label.setPos(x0, 0)
            self.image_view.addItem(label)
            self.fov_labels.append(label)
            x0, offset = x0 + w + GAP, offset + n_rois
        self.mean_image.setImage(image, levels=(0, 1))
        self.pixels = np.hstack(pixels)  # (global roi, y, x) of every ROI pixel
        self.labels = np.full(image.shape, -1)  # clickable ROI (global) under each pixel, set by apply_filter
        self.owner_fov, self.owner_roi = np.array(owner_fov), np.concatenate(owner_roi)
        self.curated = np.concatenate([self.fovs[fov]["curated"] for fov in self.shown_fovs])
        self.image_view.autoRange()
        self.update_colors()  # and the ROI masks, filtered
        self.select(self.selected)

    def on_position_box(self, coordinate, on):
        """Azimuth only / Elevation only: at most one ticked; none ticked colours by RF centre."""
        for other, box in self.position_boxes.items():
            if other != coordinate:
                box.setChecked(False)
        self.color_mode = coordinate if on else "centre"
        if self.shown_fovs:
            self.update_colors()

    def update_colors(self):
        """ROI colours of the FOVs shown for the colour mode, its colour bar, then the ROI masks."""
        self.colors = np.concatenate([self.runs[fov]["colors"][self.color_mode] if fov in self.runs else
                                      np.tile(np.array(GRAY, np.uint8), (len(self.fovs[fov]["curated"]), 1))
                                      for fov in self.shown_fovs])
        if self.color_mode == "centre" or not self.runs:
            self.color_bar.hide()
        else:
            left, right, bottom, top = self.edges
            limits = (left, right) if self.color_mode == "azimuth" else (bottom, top)
            self.color_bar.set(POSITION_COLORS, limits, f"RF {self.color_mode} (deg)")
        self.apply_filter()

    def filtered(self, fov):
        """ROIs of a FOV passing the filter."""
        name, run = self.filters.checkedButton().text(), self.runs.get(fov)
        none = np.zeros_like(self.fovs[fov]["curated"])
        return {"All ROIs": np.ones_like(none), "Curated": self.fovs[fov]["curated"],
                "Significant": run["roi_significant"] if run else none, "Good": run["roi_good"] if run else none}[name]

    def apply_filter(self):
        """ROI masks: the ROIs hidden by the filter as faint background, the ROIs shown in colour on top of them,
        curated ones on top. Only the ROIs shown are clickable, so where ROIs overlap a click picks the top one."""
        if not self.shown_fovs:
            return
        self.shown = np.concatenate([self.filtered(fov) for fov in self.shown_fovs])
        roi, y, x = self.pixels
        order = np.argsort(np.where(self.shown[roi], 1 + self.curated[roi], 0), kind="stable")  # painted last: on top
        roi, y, x = roi[order], y[order], x[order]
        shown = self.shown[roi]
        layer = np.zeros((*self.labels.shape, 4), np.uint8)
        layer[y, x] = np.where(shown[:, None], self.colors[roi], np.array(BACKGROUND, np.uint8))
        self.roi_layer.setImage(layer, levels=(0, 255))
        self.labels[:] = -1
        self.labels[y[shown], x[shown]] = roi[shown]
        self.plot_population()

    def on_click(self, view, event):
        point = view.getPlotItem().vb.mapSceneToView(event.scenePos())
        y, x = int(np.floor(point.y())), int(np.floor(point.x()))
        if 0 <= y < self.labels.shape[0] and 0 <= x < self.labels.shape[1]:
            roi = self.labels[y, x]
            if roi >= 0 and self.shown[roi]:
                self.select((self.owner_fov[roi], int(self.owner_roi[roi])))

    def select(self, selected):
        """Outline the ROI (fov, roi) in both views (if its FOV is shown) and plot it on the right."""
        self.selected = selected
        outline = np.zeros((*self.labels.shape, 4), np.uint8)
        if selected and selected[0] in self.placement:
            fov, roi = selected
            mask = np.zeros(self.labels.shape, bool)
            in_roi = self.pixels[0] == self.placement[fov][1] + roi
            mask[self.pixels[1][in_roi], self.pixels[2][in_roi]] = True
            outline[ndimage.binary_dilation(mask, iterations=2) & ~mask] = SELECTED
        for item in (self.top_outline, self.bottom_outline):
            item.setImage(outline, levels=(0, 255))
        self.plot_roi()
        self.selection_changed.emit()

    def selected_in_run(self):
        """The ROI selected (fov, roi) if its FOV has a run shown, else None (nothing of a ROI to save)."""
        return self.selected if self.selected and self.selected[0] in self.runs else None

    # %% Right: plots of the filtered ROIs and of the selected ROI
    def plot_population(self):
        """Gaussian coverage and RF centres of the filtered ROIs with a significant RF, over the FOVs shown."""
        runs = [fov for fov in self.shown_fovs if fov in self.runs]
        if not runs:
            self.coverage.clear()
            for item in (self.good_centres, self.other_centres):
                item.setData([], [])
            return
        left, right, bottom, top = self.edges
        azimuth, elevation = np.meshgrid(np.linspace(left, right, 271), np.linspace(bottom, top, 81))
        coverage, good_centres, other_centres = np.zeros_like(azimuth), [], []
        for fov in runs:
            run = self.runs[fov]
            rois = self.filtered(fov) & run["roi_significant"]
            good_centres.append(run["roi_gauss"][rois & run["roi_good"]][:, [1, 3]])
            other_centres.append(run["roi_gauss"][rois & ~run["roi_good"]][:, [1, 3]])
            for _, x0, sx, y0, sy, rotation in run["roi_gauss"][rois]:  # amplitude 1, cut at 2 sigma
                if sx > 0 and sy > 0:
                    dx, dy = azimuth - x0, elevation - y0
                    r2 = (((dx * np.cos(rotation) + dy * np.sin(rotation)) / sx) ** 2
                          + ((-dx * np.sin(rotation) + dy * np.cos(rotation)) / sy) ** 2)
                    coverage += np.where(r2 <= 4, np.exp(-r2 / 2), 0)
        good_centres, other_centres = np.vstack(good_centres), np.vstack(other_centres)
        self.coverage.setImage(coverage, levels=(0, coverage.max() or 1))
        self.coverage.setRect(self.screen_rect)
        self.screen_plots[2].setTitle(f"Gaussian coverage ({len(good_centres) + len(other_centres)} RFs)")
        self.good_centres.setData(good_centres[:, 0], good_centres[:, 1])
        self.other_centres.setData(other_centres[:, 0], other_centres[:, 1])

    def roi_items(self):
        """Plot items of the selected ROI (cleared before each ROI)."""
        return (self.rf_ellipse, self.strf_thin, self.strf_thick, self.strf_ellipse, self.selected_centre,
                self.actual_trace, self.predicted_trace)

    def plot_roi(self):
        """RF, stRF, ellipses, RF centre and trace of the selected ROI."""
        self.rf_image.clear()
        for item in self.roi_items():
            item.setData([], [])
        self.trace_plot.setTitle("Predicted trace")
        self.screen_plots[0].setTitle(SCREEN_TITLES[0])
        if self.selected is None:
            self.roi_info.setText("")
            return
        fov, roi = self.selected
        run = self.runs.get(fov)
        name = f"{fov.split('/')[-1]} ROI {roi}"
        n = run["neuron"][roi] if run else -1
        if run is None or n < 0:
            self.roi_info.setText(f"{name} ({'no RF run' if run is None else 'not fitted'})")
            return
        rf = run["rf"]
        kind = "good RF" if run["good"][n] else "significant RF" if run["significant"][n] else "not significant"
        self.roi_info.setText(f"{name} ({kind})")
        self.show_traces(fov, n)
        if not run["significant"][n]:
            self.screen_plots[0].setTitle(f"RF not significant: EV {rf['explainedVariance'][n]:.3f}, "
                                          f"p {rf['pValues'][n]:.3f}")
            return

        delay = rf["optimalDelays"][n]
        frame = np.nan_to_num(chosen_rf(rf, run["maps"], n)[:, :, delay]).T  # [rows x cols], row 0 at the bottom
        peak = np.abs(frame).max() or 1
        left, right, bottom, top = run["edges"]  # the FOV's kept area, mirrored for the right hemisphere
        self.rf_image.setImage(frame, levels=(-peak, peak))
        self.rf_image.setRect(QRectF(left, bottom, right - left, top - bottom))
        _, x0, sx, y0, sy, rotation = run["gauss"][n]
        t = np.linspace(0, 2 * np.pi, 100)
        u, v = 2 * sx * np.cos(t), 2 * sy * np.sin(t)
        self.rf_ellipse.setData(x0 + u * np.cos(rotation) - v * np.sin(rotation),
                                y0 + u * np.sin(rotation) + v * np.cos(rotation))
        self.selected_centre.setData([x0], [y0])

        # stRF over the whole screen, as the saved figure (single_session_plots.plot_strf)
        layout = strf_traces(rf, run["maps"], run["gauss"], run["edges"], run["meta"]["rfDelays"], n)
        for item, inside in ((self.strf_thin, False), (self.strf_thick, True)):
            traces = [(x, y) for x, y, square_inside in layout["traces"] if square_inside == inside]
            if traces:  # one item per thickness: traces joined, NaN between them
                item.setData(np.concatenate([np.append(x, np.nan) for x, _ in traces]),
                             np.concatenate([np.append(y, np.nan) for _, y in traces]))
        self.strf_ellipse.setData(*layout["ellipse"])
        self.screen_plots[0].setTitle(f"RF: {SUBFIELD_NAMES[rf['bestSubfields'][n]]}, delay "
                                      f"{run['meta']['rfDelays'][delay]:.3f} s, EV {rf['explainedVariance'][n]:.3f}, "
                                      f"peak/noise {rf['peakToNoise'][n]:.2f}")

    def show_traces(self, fov, n):
        """Trace as fit and prediction of neuron n; rebuilt in a thread the first time for the FOV's run."""
        run = self.runs[fov]
        key = (str(self.session_path), fov, run["revision"])
        result = self.traces.get(key)
        if isinstance(result, str):
            self.trace_plot.setTitle(f"Predicted trace: could not rebuild the traces ({result})")
        elif result is not None:
            times, actual, predicted = result
            self.actual_trace.setData(times, actual[:, n])
            self.predicted_trace.setData(times, predicted[:, n])
        else:
            self.trace_plot.setTitle("Predicted trace: rebuilding the traces of this FOV and run…")
            if key not in self.computing:
                self.computing.add(key)
                threading.Thread(target=self.rebuild_traces, args=(key, run, self.one_root), daemon=True).start()

    def rebuild_traces(self, key, run, one_root):
        """In a thread, with its own ONE instance: model_traces of the FOV's run (float32 to save memory)."""
        try:
            one = One(one_root, mode="local")
            times, actual, predicted, _ = model_traces(one, key[0], key[1], run["rf"], run["meta"])
            result = (times, actual.astype(np.float32), predicted.astype(np.float32))
        except Exception as error:
            result = f"{type(error).__name__}: {error}"
        self.traces_ready.emit((key, result))

    def on_traces(self, payload):
        key, result = payload
        self.computing.discard(key)
        if key[0] != str(self.session_path):
            return
        self.traces[key] = result
        if self.selected and self.selected[0] == key[1] and self.runs.get(key[1], {}).get("revision") == key[2]:
            self.plot_roi()
