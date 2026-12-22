"""Middle and right of the RF-mapping app: the FOVs of a session and the RFs of the run selected.

Middle: mean images of the FOVs ticked, side by side (named with the hemisphere they were mapped as), and under them
their ROI masks (a FOV with several z-planes shows one, chosen under its tick box, and only the ROIs of that plane),
filtered (all, curated, significant, good): ROIs not curated very light gray, curated ROIs gray, significant RFs as an
outline and good RFs filled, both coloured by RF centre (2D colour map), or with "Azimuth only" / "Elevation only" by
the azimuth or elevation of the RF centre (colour bar pinned in the view). A click on either view selects a ROI.
Right, on the stimulus screen (azimuth > 0 contralateral: right-hemisphere FOVs mirrored, as in the saved plots):
the selected ROI's RF, its stRF (RF over delays, one trace per stimulus square, as the saved stRF figures; also for a
fitted ROI without a significant RF, then without Gaussian), the Gaussian coverage and the RF centres of the filtered
ROIs, with an azimuth and an elevation band setting the range the ROI colours span (narrowed, RF centres crowded in
one area get more distinct colours);
then the selected ROI's trace as fit and the model prediction, rebuilt once per FOV and run in a thread (a joint map:
its sessions one after another, each start marked).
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
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QHBoxLayout, QLabel, QPushButton, QRadioButton, QSplitter,
                               QVBoxLayout, QWidget)
from scipy import ndimage

from single_session_plots import (AZIMUTH_LABEL, POSITION_COLORS, RF_MAP_COLORS, SUBFIELD_NAMES, chosen_rf,
                                  load_fov_image, load_runs, model_traces, strf_traces)

pg.setConfigOptions(imageAxisOrder="row-major", background="w", foreground="k", antialias=True)

GAP = 20  # pixels between FOV images side by side
SELECTED = (255, 40, 40, 255)  # outline of the selected ROI
GRAY = (150, 150, 150, 255)  # curated ROIs without a significant RF (and the colour of a ROI without one)
LIGHT_GRAY = (210, 210, 210, 255)  # ROIs not curated
BACKGROUND = (238, 238, 238, 255)  # ROIs hidden by the filter: shown faintly, not clickable
FILTERS = ("All ROIs", "Curated", "Significant", "Good")
RF_COLORS = pg.ColorMap(np.linspace(0, 1, 256), (RF_MAP_COLORS(np.linspace(0, 1, 256)) * 255).astype(np.uint8))
SCREEN_TITLES = ("RF", "stRF (RF over delays, one trace per square)", "Gaussian coverage", "RF centres")


def subfield_and_delay(maps, n, thresh_subfield):
    """Subfield (0 ON, 1 OFF, 2 ON+OFF), its signs and the optimal delay of neuron n, chosen by the rules the mapper
    uses for significant RFs (mapAverageRF steps 7-8), which saves them only for those: to show the estimated RF of a
    neuron without a significant one."""
    rf = maps[n].copy()  # [cols x rows x delays x ON/OFF]
    rf[..., 1] *= -1  # OFF flipped: positive = driven by black
    mean_rf = rf.mean(2)
    peaks = [mean_rf[..., s].flat[np.nanargmax(np.abs(mean_rf[..., s]))] for s in range(2)]
    signs = np.sign(peaks)
    combined = (mean_rf[..., 0] * signs[0] + mean_rf[..., 1] * signs[1]) / 2
    strengths = [abs(peaks[0]), abs(peaks[1]), np.nanmax(combined)]
    subfield = 2 if strengths[2] > thresh_subfield * max(strengths) else int(np.argmax(strengths))
    chosen = rf[..., subfield] * signs[subfield] if subfield < 2 else (rf[..., 0] * signs[0] + rf[..., 1] * signs[1]) / 2
    return subfield, signs, int(np.argmax(np.nanmax(chosen, axis=(0, 1))))


def outline_pixels(pixels, shape):
    """Which ROI pixels (roi, y, x) of an image of this shape are on their ROI's outline: those with a neighbour
    outside the ROI, then those next to them (2 pixels thick, so it is still seen with the FOVs shown whole)."""
    roi, y, x = pixels
    height, width = shape
    keys = (roi * height + y) * width + x  # each ROI pixel
    edge, inside = np.zeros(len(roi), bool), keys
    for _ in range(2):  # second pass: next to the first pass's edge pixels (no longer inside)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            edge |= ((ny < 0) | (ny >= height) | (nx < 0) | (nx >= width)
                     | ~np.isin((roi * height + ny) * width + nx, inside))
        inside = keys[~edge]
    return edge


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
        self.planes = {}  # z-plane shown of each FOV
        self.fov_panels, self.plane_rows, self.plane_buttons = [], {}, {}  # see fov_panel
        self.traces, self.computing = {}, set()  # model traces per (session, FOV, revision)
        self.loaded_runs = {}  # runs of the session shown, per (signal, revision), as loaded (load_runs)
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
        self.fov_row.addWidget(QLabel("FOVs:"), alignment=Qt.AlignTop)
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

    def fov_panel(self, fov):
        """Tick box of a FOV and, under it if the FOV has several z-planes, the buttons choosing the plane shown."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 12, 0)
        box = self.fov_boxes[fov] = QCheckBox(fov.split("/")[-1], checked=True)
        box.clicked.connect(lambda _: self.on_fov_box(box))
        layout.addWidget(box)
        n_planes = self.fovs[fov]["images"].shape[2]
        if n_planes > 1:
            row = self.plane_rows[fov] = QWidget()  # shown only while the FOV is ticked
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(QLabel("Plane:"))
            self.plane_buttons[fov] = [QRadioButton(str(plane)) for plane in range(n_planes)]
            for plane, button in enumerate(self.plane_buttons[fov]):
                button.clicked.connect(lambda _, plane=plane: self.on_plane(fov, plane))
                row_layout.addWidget(button)
            layout.addWidget(row)
        layout.addStretch()
        return panel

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
        # Colour range of the ROIs: an azimuth and an elevation band, dragged by their edges (or moved whole); RF
        # centres crowded in one area get more distinct colours when the bands are narrowed around them
        band = {"brush": pg.mkBrush(0, 0, 0, 0), "hoverBrush": pg.mkBrush(0, 0, 0, 25), "pen": pg.mkPen("k", width=2),
                "hoverPen": pg.mkPen("k", width=3)}
        self.azimuth_crop = pg.LinearRegionItem(orientation="vertical", **band)
        self.elevation_crop = pg.LinearRegionItem(orientation="horizontal", **band)
        for crop in (self.azimuth_crop, self.elevation_crop):
            crop.sigRegionChangeFinished.connect(self.on_crop)
            self.screen_plots[3].addItem(crop)

        self.trace_plot = plots.addPlot(row=len(SCREEN_TITLES), col=0, title="Predicted trace")  # drag and zoom
        self.trace_plot.setLabel("left", "z-scored")
        self.trace_plot.setLabel("bottom", "Time (s)")
        self.trace_plot.addLegend(offset=(-5, 5))
        self.actual_trace = self.trace_plot.plot(pen=pg.mkPen((150, 150, 150), width=0.8), name="trace (as fit)")
        self.predicted_trace = self.trace_plot.plot(pen=pg.mkPen((0, 150, 60), width=1.2), name="model prediction")
        self.session_lines = []  # joint map: start of each session on the trace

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
            self.selected, self.traces, self.loaded_runs = None, {}, {}
        elif reload:  # traces that could not be rebuilt are tried again (e.g. a joint session converted since)
            self.traces = {key: result for key, result in self.traces.items() if not isinstance(result, str)}
            self.loaded_runs = {}  # runs added or deleted (Export again, then a run of the same name)
        if other_session or reload:
            self.fovs = self.load_fovs()
            planes = {} if other_session else self.planes  # the same session keeps the planes shown
            self.planes = {fov: min(planes.get(fov, 0), data["images"].shape[2] - 1) for fov, data in self.fovs.items()}
            for panel in self.fov_panels:
                self.fov_row.removeWidget(panel)
                panel.deleteLater()
            self.fov_boxes, self.plane_rows, self.plane_buttons = {}, {}, {}
            self.fov_panels = [self.fov_panel(fov) for fov in self.fovs]
            for i, panel in enumerate(self.fov_panels):
                self.fov_row.insertWidget(1 + i, panel)
        if not self.fovs:
            self.clear()
            return

        runs = []
        if revision is not None:  # nothing of a run unless one is selected; read from disk the first time only
            if (signal, revision) not in self.loaded_runs:
                try:
                    self.loaded_runs[signal, revision] = load_runs(self.one, session_path, signal, revision)[1]
                except FileNotFoundError:
                    self.loaded_runs[signal, revision] = []
            runs = self.loaded_runs[signal, revision]
        self.load_runs(runs)
        if self.selected is None or self.selected[0] not in self.fovs:
            self.selected = self.default_roi()
            if self.selected:  # show its plane
                fov, roi = self.selected
                self.planes[fov] = int(self.fovs[fov]["roi_planes"][roi])
        self.show_fovs()

    def load_fovs(self):
        """Mean image of each z-plane (0-1), ROI pixels (roi, y, x), plane of each ROI, curated ROIs and outline pixels
        of each FOV of the session."""
        if self.one is None or self.session_path is None:
            return {}
        try:
            collections = sorted(self.one.list_collections(self.session_path, collection="alf/FOV_??"))
        except Exception:  # session not in the ONE index
            return {}
        fovs = {}
        for fov in collections:
            images, rois, roi_planes = load_fov_image(self.one, self.session_path, fov)
            fovs[fov] = {"images": images, "pixels": rois["masks"].coords, "roi_planes": roi_planes,
                         "curated": rois["mpciROITypes"] == 1,
                         # outline of significant RFs
                         "edge": outline_pixels(rois["masks"].coords, images.shape[:2])}
        return fovs

    def load_runs(self, runs):
        """Per ROI of each FOV: its neuron in the run (-1: not fitted), significant, good, Gaussian and colour; the
        screen spans the kept area of every FOV, and the ROI colours span the bands of the RF centres plot (reset to
        the whole screen when the screen changes)."""
        self.runs = {}
        for run in runs:
            n_rois = len(self.fovs[run["fov"]]["curated"])
            neuron = np.full(n_rois, -1)
            neuron[run["rf"]["mpciROIs"]] = np.arange(len(run["rf"]["mpciROIs"]))
            significant, good = np.zeros(n_rois, bool), np.zeros(n_rois, bool)
            significant[run["rf"]["mpciROIs"]], good[run["rf"]["mpciROIs"]] = run["significant"], run["good"]
            self.runs[run["fov"]] = {**run, "neuron": neuron, "roi_significant": significant, "roi_good": good,
                                     "roi_gauss": run["gauss"][neuron]}  # rows of ROIs not fitted are meaningless
        for crop in (self.azimuth_crop, self.elevation_crop):
            crop.setVisible(bool(self.runs))
        if not self.runs:
            self.coverage.clear()
            self.centre_map.clear()
            return
        edges = np.array([run["edges"] for run in self.runs.values()])
        new_edges = left, right, bottom, top = (float(edges[:, 0].min()), float(edges[:, 1].max()),
                                                float(edges[:, 2].min()), float(edges[:, 3].max()))
        if new_edges != getattr(self, "edges", None):  # another screen: colours span all of it again
            self.edges = new_edges
            self.screen_rect = QRectF(left, bottom, right - left, top - bottom)
            for crop, low, high in ((self.azimuth_crop, left, right), (self.elevation_crop, bottom, top)):
                crop.blockSignals(True)
                crop.setBounds((low, high))
                crop.setRegion((low, high))
                crop.blockSignals(False)
            for plot in self.screen_plots:
                plot.setRange(xRange=(left, right), yRange=(bottom, top), padding=0)
        self.color_runs()

    def color_runs(self):
        """ROI colours of each run per mode, across the colour range set by the bands of the RF centres plot (all the
        screen by default; RF centres outside take the colour of its edge): RF centre on the 2D colour map (drawn in
        the RF centres plot over that range), or its azimuth or elevation on POSITION_COLORS, as the saved
        rfAzimuthOverlay / rfElevationOverlay."""
        self.color_limits = left, right, bottom, top = (*map(float, self.azimuth_crop.getRegion()),
                                                        *map(float, self.elevation_crop.getRegion()))
        colormap = ColorMap2DBremm(range_x=(left, right), range_y=(bottom, top))
        for run in self.runs.values():
            run["colors"] = colors = {mode: np.tile(np.array(GRAY, np.uint8), (len(run["neuron"]), 1))
                                      for mode in ("centre", "azimuth", "elevation")}
            rois = np.flatnonzero(run["roi_significant"])
            x0, y0 = run["roi_gauss"][rois, 1], run["roi_gauss"][rois, 3]
            for roi, x, y in zip(rois, x0, y0):
                colors["centre"][roi, :3] = colormap(np.clip(x, left, right), np.clip(y, bottom, top))
            for mode, value, low, high in (("azimuth", x0, left, right), ("elevation", y0, bottom, top)):
                colors[mode][rois] = (POSITION_COLORS(np.clip((value - low) / (high - low), 0, 1)) * 255).astype(np.uint8)
        self.centre_map.setImage(colormap.get_cmap_data().transpose(1, 0, 2).astype(np.uint8), levels=(0, 255))
        self.centre_map.setRect(QRectF(left, bottom, right - left, top - bottom))
        cropped = self.color_limits != self.edges
        self.screen_plots[3].setTitle("RF centres" + (f" (colours: azimuth {left:.0f} to {right:.0f}, elevation "
                                                      f"{bottom:.0f} to {top:.0f} deg)" if cropped else ""))

    def on_crop(self):
        """A band of the RF centres plot moved: ROI colours across the new range."""
        if not self.runs:
            return
        self.color_runs()
        if self.shown_fovs:
            self.update_colors()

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
        self.clear_session_lines()
        self.roi_info.setText("")

    def clear_session_lines(self):
        for line in self.session_lines:
            self.trace_plot.removeItem(line)
        self.session_lines = []

    # %% Middle: mean images and ROI masks of the FOVs ticked
    def on_fov_box(self, box):
        if not any(b.isChecked() for b in self.fov_boxes.values()):
            box.setChecked(True)  # at least one FOV shown
            return
        self.show_fovs()

    def on_plane(self, fov, plane):
        self.planes[fov] = plane
        self.show_fovs()

    def in_plane(self, fov):
        """ROIs of a FOV in the z-plane shown."""
        return self.fovs[fov]["roi_planes"] == self.planes[fov]

    def show_fovs(self):
        """Mean images and ROIs of the FOVs ticked, side by side, each in the z-plane chosen; ROIs numbered across them
        (global index, all planes). The views are reset to the whole images only when these change (session, FOVs
        ticked), not for another run or plane."""
        self.shown_fovs = [fov for fov, box in self.fov_boxes.items() if box.isChecked()]
        for fov, row in self.plane_rows.items():
            row.setVisible(fov in self.shown_fovs)
            self.plane_buttons[fov][self.planes[fov]].setChecked(True)
        shapes = [self.fovs[fov]["images"].shape[:2] for fov in self.shown_fovs]
        image = np.ones((max(h for h, _ in shapes), sum(w for _, w in shapes) + GAP * (len(shapes) - 1)))
        for label in self.fov_labels:
            self.image_view.removeItem(label)
        self.fov_labels, self.placement, pixels, edges, owner_fov, owner_roi = [], {}, [], [], [], []
        x0 = offset = 0
        for fov, (h, w) in zip(self.shown_fovs, shapes):
            image[:h, x0:x0 + w] = self.fovs[fov]["images"][:, :, self.planes[fov]]
            in_plane = self.in_plane(fov)[self.fovs[fov]["pixels"][0]]  # only the ROIs of the plane shown
            roi, y, x = self.fovs[fov]["pixels"][:, in_plane]
            pixels.append(np.vstack([roi + offset, y, x + x0]))
            edges.append(self.fovs[fov]["edge"][in_plane])
            n_rois = len(self.fovs[fov]["curated"])
            owner_fov += [fov] * n_rois
            owner_roi.append(np.arange(n_rois))
            self.placement[fov] = x0, offset
            name = self.fov_name(fov, self.planes[fov])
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
        self.edge = np.concatenate(edges)  # outlines, as pixels
        self.owner_fov, self.owner_roi = np.array(owner_fov), np.concatenate(owner_roi)
        self.curated = np.concatenate([self.fovs[fov]["curated"] for fov in self.shown_fovs])
        layout = (self.session_path, self.shown_fovs, shapes)
        if layout != getattr(self, "layout", None):  # other images side by side: view them whole; else (another run
            self.layout = layout                     # of the session) the zoom and pan stay
            self.image_view.autoRange()
        self.update_colors()  # and the ROI masks, filtered
        self.select(self.selected)

    def fov_name(self, fov, plane):
        """"FOV_00", with the z-plane if the FOV has several: "FOV_00 plane 2"."""
        name = fov.split("/")[-1]
        return f"{name} plane {plane}" if self.fovs[fov]["images"].shape[2] > 1 else name

    def on_position_box(self, coordinate, on):
        """Azimuth only / Elevation only: at most one ticked; none ticked colours by RF centre."""
        for other, box in self.position_boxes.items():
            if other != coordinate:
                box.setChecked(False)
        self.color_mode = coordinate if on else "centre"
        if self.shown_fovs:
            self.update_colors()

    def update_colors(self):
        """ROI colours of the FOVs shown for the colour mode (and which ROIs have a significant and a good RF in the
        run), its colour bar, then the ROI masks."""
        self.colors = np.concatenate([self.runs[fov]["colors"][self.color_mode] if fov in self.runs else
                                      np.tile(np.array(GRAY, np.uint8), (len(self.fovs[fov]["curated"]), 1))
                                      for fov in self.shown_fovs])
        none = {fov: np.zeros_like(self.fovs[fov]["curated"]) for fov in self.shown_fovs}
        self.significant, self.good = (np.concatenate([self.runs[fov][key] if fov in self.runs else none[fov]
                                                       for fov in self.shown_fovs])
                                       for key in ("roi_significant", "roi_good"))
        if self.color_mode == "centre" or not self.runs:
            self.color_bar.hide()
        else:
            left, right, bottom, top = self.color_limits  # the colour range of the RF centres plot's bands
            limits = (left, right) if self.color_mode == "azimuth" else (bottom, top)
            self.color_bar.set(POSITION_COLORS, limits, f"RF {self.color_mode} (deg)")
        self.apply_filter()

    def filtered(self, fov):
        """ROIs of a FOV passing the filter, in the z-plane shown."""
        name, run = self.filters.checkedButton().text(), self.runs.get(fov)
        none = np.zeros_like(self.fovs[fov]["curated"])
        return self.in_plane(fov) & {
            "All ROIs": np.ones_like(none), "Curated": self.fovs[fov]["curated"],
            "Significant": run["roi_significant"] if run else none, "Good": run["roi_good"] if run else none}[name]

    def apply_filter(self):
        """ROI masks: the ROIs hidden by the filter as faint background; the ROIs shown on top of them by kind, each
        kind on top of the one before: not curated very light gray, curated gray, significant RF a coloured outline
        (its inner edge pixels, found once per FOV when the session is loaded), good RF filled in colour. Only the ROIs shown are clickable (an outlined ROI also
        inside its outline), so where ROIs overlap a click picks the top one."""
        if not self.shown_fovs:
            return
        self.shown = np.concatenate([self.filtered(fov) for fov in self.shown_fovs])
        kind = np.select([~self.shown, self.good, self.significant, self.curated], [0, 4, 3, 2], 1)  # per ROI
        roi, y, x = self.pixels
        order = np.argsort(kind[roi], kind="stable")  # painted last: on top
        roi, y, x, edge = roi[order], y[order], x[order], self.edge[order]
        pixel_kind = kind[roi]
        colors = np.select([pixel_kind[:, None] == k for k in (0, 1, 2)],
                           [np.array(c, np.uint8) for c in (BACKGROUND, LIGHT_GRAY, GRAY)], self.colors[roi])
        painted = (pixel_kind != 3) | edge  # significant RFs: outline only
        layer = np.zeros((*self.labels.shape, 4), np.uint8)
        layer[y[painted], x[painted]] = colors[painted]
        self.roi_layer.setImage(layer, levels=(0, 255))
        shown = pixel_kind > 0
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
        self.clear_session_lines()
        self.trace_plot.setTitle("Predicted trace")
        self.screen_plots[0].setTitle(SCREEN_TITLES[0])
        if self.selected is None:
            self.roi_info.setText("")
            return
        fov, roi = self.selected
        run = self.runs.get(fov)
        name = f"{self.fov_name(fov, self.fovs[fov]['roi_planes'][roi])} ROI {roi}"
        n = run["neuron"][roi] if run else -1
        if run is None or n < 0:
            self.roi_info.setText(f"{name} ({'no RF run' if run is None else 'not fitted'})")
            return
        rf, significant = run["rf"], run["significant"][n]
        kind = "good RF" if run["good"][n] else "significant RF" if significant else "not significant"
        self.roi_info.setText(f"{name} ({kind})")
        self.show_traces(fov, n)
        if not significant:  # its estimated RF, without Gaussian; subfield and delay chosen here
            subfield, signs, delay = subfield_and_delay(run["maps"], n, run["settings"]["thresh_subfield"])
            rf = {**rf, "bestSubfields": rf["bestSubfields"].copy(), "subfieldSigns": rf["subfieldSigns"].copy(),
                  "optimalDelays": rf["optimalDelays"].copy()}
            rf["bestSubfields"][n], rf["subfieldSigns"][n], rf["optimalDelays"][n] = subfield, signs, delay

        delay = rf["optimalDelays"][n]
        frame = np.nan_to_num(chosen_rf(rf, run["maps"], n)[:, :, delay]).T  # [rows x cols], row 0 at the bottom
        peak = np.abs(frame).max() or 1
        left, right, bottom, top = run["edges"]  # the FOV's kept area, mirrored for the right hemisphere
        self.rf_image.setImage(frame, levels=(-peak, peak))
        self.rf_image.setRect(QRectF(left, bottom, right - left, top - bottom))
        if significant:  # Gaussian fitted only to significant RFs
            _, x0, sx, y0, sy, rotation = run["gauss"][n]
            t = np.linspace(0, 2 * np.pi, 100)
            u, v = 2 * sx * np.cos(t), 2 * sy * np.sin(t)
            self.rf_ellipse.setData(x0 + u * np.cos(rotation) - v * np.sin(rotation),
                                    y0 + u * np.sin(rotation) + v * np.cos(rotation))
            self.selected_centre.setData([x0], [y0])

        # stRF over the whole screen, as the saved figure (single_session_plots.plot_strf); without a Gaussian every
        # trace is thin
        layout = strf_traces(rf, run["maps"], run["gauss"], run["edges"], run["meta"]["rfDelays"], n)
        for item, inside in ((self.strf_thin, False), (self.strf_thick, True)):
            traces = [(x, y) for x, y, square_inside in layout["traces"] if square_inside == inside]
            if traces:  # one item per thickness: traces joined, NaN between them
                item.setData(np.concatenate([np.append(x, np.nan) for x, _ in traces]),
                             np.concatenate([np.append(y, np.nan) for _, y in traces]))
        if significant:
            self.strf_ellipse.setData(*layout["ellipse"])
        details = (f"{SUBFIELD_NAMES[rf['bestSubfields'][n]]}, delay {run['meta']['rfDelays'][delay]:.3f} s, "
                   f"EV {rf['explainedVariance'][n]:.3f}")
        self.screen_plots[0].setTitle(f"RF: {details}, peak/noise {rf['peakToNoise'][n]:.2f}" if significant else
                                      f"RF not significant: {details}, p {rf['pValues'][n]:.3f}")

    def show_traces(self, fov, n):
        """Trace as fit and prediction of neuron n; rebuilt in a thread the first time for the FOV's run."""
        run = self.runs[fov]
        key = (str(self.session_path), fov, run["revision"])
        result = self.traces.get(key)
        if isinstance(result, str):  # short: a long title would widen the plots column
            self.trace_plot.setTitle(f"Predicted trace: could not rebuild the traces ({result.split(':')[0]})")
        elif result is not None:
            times, actual, predicted, starts = result
            self.actual_trace.setData(times, actual[:, n])
            self.predicted_trace.setData(times, predicted[:, n])
            if len(starts) > 1:  # joint map: each session's start marked with its name
                for start, name in zip(starts, run["meta"]["inputs"]["sessions"]):
                    line = pg.InfiniteLine(start, pen=pg.mkPen("k", width=1, style=Qt.DashLine), label=name,
                                           labelOpts={"position": 0.95, "color": "k", "anchors": [(0, 0), (0, 0)]})
                    self.trace_plot.addItem(line)
                    self.session_lines.append(line)
        else:
            self.trace_plot.setTitle("Predicted trace: rebuilding the traces of this FOV and run…")
            if key not in self.computing:
                self.computing.add(key)
                threading.Thread(target=self.rebuild_traces, args=(key, run, self.one_root), daemon=True).start()

    def rebuild_traces(self, key, run, one_root):
        """In a thread, with its own ONE instance: model_traces of the FOV's run (float32 to save memory)."""
        try:
            one = One(one_root, mode="local")
            times, actual, predicted, _, starts = model_traces(one, key[0], key[1], run["rf"], run["meta"])
            result = (times, actual.astype(np.float32), predicted.astype(np.float32), starts)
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
