"""RF-mapping app.

Left side (connected): the raw, processed and ONE root folders; the raw sessions (<raw>/2P/<subject>/<YYYYMMDD>/<n>,
loaded as the tree is expanded; light green once converted, then expandable to the session's files and folders in the
ONE root, any of which selects the session; a dataset has a "?" whose tooltip is its documentation and its dimensions
in the file) and, next to them, the RF runs of the
session selected (the latest selected first; the run selected is highlighted); the session and its number of FOVs,
and the steps with their settings: convert to ONE (every exporter that finds data in the session, each with its settings
in its own group: 2P, sparse noise, wheel) and map average RF
(main settings in the panel, all of them in a popup), each with its own button. Joint map chooses, in a popup, other
sessions of the same Suite2p run (same ROIs) to map together with the session: those not yet converted are converted
then, with the session's exporter settings and batch, and their FOVs join the hemisphere choices; Map average RF then
maps them all, the results, with the list of sessions, saved in the session selected only. Each run in the list
(with its number of sessions) has a Settings popup with the run's settings (meta.json): edited, they map the session
again (Run again). Selecting a converted session fills the converter fields with the settings it was converted with
(alf/_fanci_conversion.meta.json, written by OneConverter); selecting a run fills the mapper fields, the hemispheres,
the joint sessions and the sparse-noise shape and edges with those of the run (its meta.json).
Steps run one job at a time in a separate process (worker.py), which Stop ends.
Middle and right (viewer.py): the FOVs of the session selected and the RFs of the run selected; Save plots, under the
ROI plots, writes the selected ROI's figures and the run's overlay figures (PNG and SVG) into a folder chosen in a
popup.

Run from the repo folder: .venv/Scripts/python.exe UIApp/app.py
"""
import ast
import html
import inspect
import io
import json
import logging
import re
import sys
import warnings
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QObject, QProcess, QProcessEnvironment, Qt, QTimer
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QAbstractSlider, QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView,
                               QMessageBox, QLabel, QLineEdit, QMainWindow, QPlainTextEdit, QProgressBar, QPushButton,
                               QScrollArea, QScrollBar, QSpinBox, QSplitter, QTreeWidget, QTreeWidgetItem,
                               QTreeWidgetItemIterator, QVBoxLayout, QWidget)

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from mapAverageRF import DEFAULT_SETTINGS  # noqa: E402
from one.alf.exceptions import ALFWarning  # noqa: E402
from one.alf.spec import is_valid  # noqa: E402
from OneConverter import explain_dataset  # noqa: E402
from OneConverter.exporters.mpci import MpciExporter  # noqa: E402  (exporters: their default settings)
from OneConverter.exporters.sparse_noise import SparseNoiseExporter  # noqa: E402
from OneConverter.exporters.wheel import WheelExporter  # noqa: E402
from viewer import Viewer  # noqa: E402  (middle and right)

logging.getLogger("one").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=ALFWarning)

MODALITY = "2P"  # raw and processed sessions are in <root>/2P/<subject>/<YYYYMMDD>/<n>
DEFAULT_PATHS = {"raw": "//10.233.25.135/FANCiNAS1/Data", "processed": "//10.233.25.135/FANCiNAS1/Processed",
                 "one_root": str(REPO / "MOsRoot")}
PATH_LABELS = {"raw": "Raw data root", "processed": "Processed data root", "one_root": "ONE root"}
WORKER = Path(__file__).parent / "worker.py"
STIMULUS_KEYS = ("sparse_noise_shape", "stimulus_edges_deg")  # sparse-noise settings also used by mapping
EXPORTER_TITLES = {"MpciExporter": "2P", "SparseNoiseExporter": "Sparse noise", "WheelExporter": "Wheel"}
MAIN_MAP_SETTINGS = ("signal", "rf_time_limits", "n_shifts", "l1_enabled", "running_regressor")
META_NAME = "_ss_averageRFRun.meta.json"
CONVERSION_RECORD = "alf/_fanci_conversion.meta.json"  # OneConverter's record of a session's conversion
ROLE = Qt.UserRole
CONVERTED_COLOR = QColor("#c8eec8")  # sessions converted into the ONE root, and their date and subject folders
HELP_COLOR = QColor("#1f5fbf")  # the "?" of a dataset in the session tree
MAIN_BUTTON = ("QPushButton {background: #1f5fbf; color: white; font-weight: bold; font-size: 11pt; min-height: 40px;"
               " border-radius: 4px; padding: 0 14px;} QPushButton:hover {background: #2a6fd6;}"
               " QPushButton:disabled {background: #c9c9c9; color: #7a7a7a;}")  # Convert to ONE, Map average RF, Save plots
STEP_BOX = ("QGroupBox#step {background: white; border: 1px solid #c4c9d1; border-radius: 8px; margin-top: 16px;"
            " padding-top: 8px; font-weight: bold; font-size: 11pt;}"
            " QGroupBox#step::title {subcontrol-origin: margin; left: 6px; padding: 0 4px; color: #2b3440;}")
# 1. Convert to ONE and 2. Map average RF: white cards; the exporter groups inside Convert keep the default outline


class NoWheelChanges(QObject):
    """Installed on the app: the mouse wheel never changes a spin box, drop-down or slider; over one, it scrolls what
    holds it instead (the event goes on to the parent), so scrolling down the settings cannot change them."""

    def eventFilter(self, watched, event):
        if (event.type() == QEvent.Wheel and isinstance(watched, (QAbstractSpinBox, QComboBox, QAbstractSlider))
                and not isinstance(watched, QScrollBar)):
            event.ignore()
            return True
        return False


def as_text(value):
    """A setting as editable text; sequences as comma-separated items."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (tuple, list)):
        return ", ".join(as_text(v) for v in value)
    return repr(value) if isinstance(value, float) else str(value)  # repr: the exact float back


def from_text(text):
    """Text back to a setting: a Python literal ("0.2, 1.0" is a tuple, "None" None, empty None), else the text."""
    text = text.strip()
    if not text:
        return None
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def field_value(key, field):
    """Value of a settings field; right_hemisphere_fovs is a comma-separated list of FOV names."""
    if isinstance(field, QCheckBox):
        return field.isChecked()
    if isinstance(field, QComboBox):
        return field.currentText()
    if isinstance(field, QSpinBox):
        return field.value()
    if key == "right_hemisphere_fovs":
        return [fov.strip() for fov in field.text().split(",") if fov.strip()]
    return from_text(field.text())


def settings_field(key, value):
    """An editable field for one RF-mapper setting."""
    if key == "signal":
        field = QComboBox()
        field.addItems(["traces", "deconvolved"])
        field.setCurrentText(value)
    elif isinstance(value, bool):
        field = QCheckBox(checked=value)
    else:
        field = QLineEdit(as_text(value))
    return field


class SettingsDialog(QDialog):
    """Popup with all RF-mapper settings; fixed ones are shown but cannot be changed. values() reads them back."""

    def __init__(self, parent, title, settings, action, fixed=()):
        super().__init__(parent)
        self.setWindowTitle(title)
        content = QWidget()
        form = QFormLayout(content)
        self.fields = {}
        for key, value in settings.items():
            field = self.fields[key] = settings_field(key, value)
            field.setEnabled(key not in fixed)
            form.addRow(key, field)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        buttons = QDialogButtonBox()
        buttons.addButton(action, QDialogButtonBox.AcceptRole)
        buttons.addButton(QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(scroll)
        layout.addWidget(buttons)
        self.resize(480, 700)

    def values(self):
        return {key: field_value(key, field) for key, field in self.fields.items()}


class JointMapDialog(QDialog):
    """Popup of Joint map: a Suite2p run (batch) holding the session selected and, as checkboxes, its other sessions,
    each marked converted or not; ticked: the sessions chosen before. values() gives the batch and the sessions ticked
    ({subject, date, number}); none ticked: no joint map."""

    def __init__(self, parent, batches, selected, session, converted, chosen=()):
        super().__init__(parent)
        self.setWindowTitle("Joint map")
        self.batches, self.session, self.converted, self.chosen = batches, session, converted, list(chosen)
        self.batch = QComboBox()
        self.batch.addItems(list(batches))
        if selected in batches:
            self.batch.setCurrentText(selected)
        self.batch.currentTextChanged.connect(self.fill)
        self.boxes, self.list = [], QVBoxLayout()
        intro = QLabel(f"Sessions mapped together with <b>{session_label(session)}</b> (same ROIs: from the same "
                       "Suite2p run). Those not converted are converted to ONE now; then map them with Map average "
                       "RF. Results and the list of sessions are saved in the session selected only.")
        intro.setWordWrap(True)
        buttons = QDialogButtonBox()
        self.ok = buttons.addButton(QDialogButtonBox.Ok)
        buttons.addButton(QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form = QFormLayout()
        form.addRow("Suite2p run", self.batch)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addLayout(self.list)
        layout.addWidget(buttons)
        self.fill()
        self.resize(460, 220)

    def fill(self):
        """A checkbox per session of the batch, other than the session selected."""
        for box in self.boxes:
            self.list.removeWidget(box)
            box.deleteLater()
        self.boxes = []
        for session in self.batches.get(self.batch.currentText(), []):
            if session == self.session:
                continue
            key = (session["subject"], session["date"], session["number"])
            box = QCheckBox(f"{session_label(session)}  ({'converted' if key in self.converted else 'not converted'})",
                            checked=session in self.chosen)
            box.setProperty("session", json.dumps(session))
            self.list.addWidget(box)
            self.boxes.append(box)
        if not self.boxes:
            label = QLabel("No other session in this Suite2p run.")
            self.list.addWidget(label)
            self.boxes.append(label)

    def values(self):
        return self.batch.currentText(), [json.loads(box.property("session")) for box in self.boxes
                                          if isinstance(box, QCheckBox) and box.isChecked()]


def iso_date(date):
    return f"{date[:4]}-{date[4:6]}-{date[6:]}"


def session_label(session):
    """subject/YYYY-MM-DD/NNN, as the session's folder in the ONE root (and in joint_sessions)."""
    return f"{session['subject']}/{iso_date(session['date'])}/{session['number']:03d}"


def subfolders(folder, pattern):
    """Names of the subfolders whose name matches pattern."""
    return [p.name for p in Path(folder).iterdir() if p.is_dir() and re.fullmatch(pattern, p.name)]


def file_dimensions(path):
    """Dimensions of a dataset as stored in its file, read without loading the data: shape and type of an array
    (.npy, .sparse_npz), keys of a JSON object, otherwise the file size."""
    if path.suffix == ".npy":
        with open(path, "rb") as file:
            version = np.lib.format.read_magic(file)
            read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                           else np.lib.format.read_array_header_2_0)
            shape, _, dtype = read_header(file)
        return f"[{', '.join(map(str, shape))}], {dtype}"
    if path.suffix == ".sparse_npz":
        with np.load(path) as stored:
            return (f"[{', '.join(map(str, stored['shape']))}], {stored['data'].dtype}, sparse: "
                    f"{stored['data'].size:,} non-zero values")
    if path.suffix == ".json":
        content = json.loads(path.read_text())
        if isinstance(content, dict):
            return "keys " + ", ".join(content)
    return f"{path.stat().st_size:,} bytes"


class DatasetItem(QTreeWidgetItem):
    """A dataset file in the session tree, with a "?" in column 1 whose tooltip (built on the first hover) is the
    dataset's documentation and its dimensions in the file."""

    def __init__(self, parent, path, tooltip):
        super().__init__(parent, [path.name, "?"])
        self.path, self.tooltip, self.tip = path, tooltip, None
        self.setTextAlignment(1, Qt.AlignCenter)
        self.setForeground(1, QBrush(HELP_COLOR))

    def data(self, column, role):
        if column == 1 and role == Qt.ToolTipRole:
            if self.tip is None:
                self.tip = self.tooltip(self.path)
            return self.tip
        return super().data(column, role)


class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Average RF mapping")
        self.session = self.session_item = self.revision_selected = self.job = self.detector = None
        self.batch_finder = self.joint = None  # joint: Suite2p batch and sessions chosen to map with the session selected
        self.detected = {}  # (paths, session) -> exporters and their settings
        self.batches = {}  # (paths, session) -> Suite2p runs holding the session (event of the worker's batches step)
        self.job_started = set()  # steps of the running job that have started (a joint map may also convert)
        self.found = None  # exporters detected for the session selected, with their settings (None: not detected)
        self.conversion = None  # record of the conversion of the session selected (None: not converted, or no record)
        self.viewer = Viewer()
        self.viewer.save_button.setStyleSheet(MAIN_BUTTON)
        self.viewer.save_button.clicked.connect(self.save_plots)
        self.viewer.selection_changed.connect(self.update_controls)

        splitter = QSplitter(Qt.Horizontal)
        for panel in (self.left_panel(), self.viewer.middle, self.viewer.right):
            splitter.addWidget(panel)
        splitter.setSizes([500, 600, 420])
        self.setCentralWidget(splitter)
        self.scan()

    # %% Layout of the left side
    def left_panel(self):
        paths = QWidget()
        form = QFormLayout(paths)
        form.setContentsMargins(0, 0, 0, 0)
        self.paths = {}
        for key, label in PATH_LABELS.items():
            edit, browse = QLineEdit(DEFAULT_PATHS[key]), QPushButton("…")
            browse.setFixedWidth(28)
            browse.clicked.connect(lambda _, edit=edit: self.browse(edit))
            edit.editingFinished.connect(self.scan)
            row = QHBoxLayout()
            row.addWidget(edit)
            row.addWidget(browse)
            form.addRow(label, row)
            self.paths[key] = edit
        self.scanned = None

        self.tree = QTreeWidget()  # raw sessions; light green once converted into the ONE root
        self.tree.setHeaderLabels(["Session", ""])  # 1: the "?" of the datasets of a converted session
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.Fixed)
        self.tree.setColumnWidth(1, 20)
        self.tree.setTextElideMode(Qt.ElideMiddle)  # long dataset names keep their attribute and extension
        self.tree.itemExpanded.connect(self.on_expand)
        self.tree.currentItemChanged.connect(self.on_tree)
        self.run_list = QTreeWidget()  # RF runs (revisions) of the session selected
        self.run_list.setHeaderLabels(["RF run", "Signal", "Sessions", "Good / sig. / curated", ""])  # 4: Settings
        self.run_list.setRootIsDecorated(False)
        self.run_list.setStyleSheet(  # the run shown: clearly highlighted, also when the list is not focused
            "QTreeWidget::item:selected, QTreeWidget::item:selected:!active "
            "{background: #1f5fbf; color: white; font-weight: bold;}")
        self.run_list.currentItemChanged.connect(self.on_run)
        self.run_list.itemSelectionChanged.connect(self.keep_run_selected)
        lists = QSplitter(Qt.Horizontal)
        lists.addWidget(self.tree)
        lists.addWidget(self.run_list)
        lists.setSizes([170, 330])
        top = QWidget()
        layout = QVBoxLayout(top)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(paths)
        layout.addWidget(lists, 1)  # the lists take the height left

        self.status = QLabel("Select a session.")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.bars, self.step_buttons = {}, {}

        convert = QGroupBox("1. Convert to ONE", objectName="step")
        convert.setStyleSheet(STEP_BOX)
        layout = QVBoxLayout(convert)
        self.detection = QLabel()  # detection of the exporters of the session selected
        self.detection.setWordWrap(True)
        layout.addWidget(self.detection)
        # One group per exporter: every exporter that finds data in the session is exported, with these settings
        self.exporter_groups = {name: QGroupBox(title) for name, title in EXPORTER_TITLES.items()}
        form = QFormLayout(self.exporter_groups["MpciExporter"])
        self.batch = QComboBox()  # Suite2p runs holding the session, listed when its exporters are detected
        self.batch.setPlaceholderText("listed once the session's exporters are detected")
        self.mid_frame_times = QCheckBox(checked=MpciExporter.settings["mid_frame_times"])
        self.mid_frame_times.setToolTip("Time each FOV at the middle of its share of the frame (DI3) window, "
                                        "instead of at its start.")
        form.addRow("Suite2p run", self.batch)
        form.addRow("Mid-frame times", self.mid_frame_times)
        form = QFormLayout(self.exporter_groups["SparseNoiseExporter"])
        self.stimulus = {key: QLineEdit(as_text(SparseNoiseExporter.settings[key])) for key in STIMULUS_KEYS}
        self.stimulus["stimulus_edges_deg"].setToolTip("Also used by Map average RF.")
        form.addRow("Shape (rows, cols)", self.stimulus["sparse_noise_shape"])
        form.addRow("Edges (deg: L, R, B, T)", self.stimulus["stimulus_edges_deg"])
        self.stimulus_values = {}  # byte value of each square colour in SparseNoise_Log.bin
        for colour, value in SparseNoiseExporter.settings["stimulus_values"].items():
            self.stimulus_values[colour] = QSpinBox(minimum=-128, maximum=255, value=value)
            self.stimulus_values[colour].setToolTip(f"Byte value of the {colour} squares in SparseNoise_Log.bin.")
            form.addRow(f"{colour.capitalize()} value", self.stimulus_values[colour])
        form = QFormLayout(self.exporter_groups["WheelExporter"])
        self.encoder_counts = QSpinBox(minimum=1, maximum=10 ** 7,
                                       value=WheelExporter.settings["encoder_counts_per_revolution"])
        form.addRow("Encoder counts per revolution", self.encoder_counts)
        for group in self.exporter_groups.values():
            group.layout().setRowWrapPolicy(QFormLayout.WrapLongRows)  # narrow panel: field under its label
            layout.addWidget(group)
        self.force_export = QCheckBox("Export again (deletes the session's RF runs and plots)")
        self.force_export.toggled.connect(self.on_force_export)
        layout.addWidget(self.force_export)
        layout.addWidget(self.action_row("Convert to ONE", ["convert"]))

        mapper = QGroupBox("2. Map average RF", objectName="step")
        mapper.setStyleSheet(STEP_BOX)
        form = QFormLayout(mapper)
        self.map_fields = {"signal": QComboBox(), "rf_time_limits": QLineEdit(as_text(DEFAULT_SETTINGS["rf_time_limits"])),
                           "n_shifts": QSpinBox(), "l1_enabled": QCheckBox(), "running_regressor": QCheckBox()}
        self.map_fields["signal"].addItems(["traces", "deconvolved"])
        self.map_fields["signal"].setCurrentText(DEFAULT_SETTINGS["signal"])
        self.map_fields["n_shifts"].setRange(1, 100000)
        self.map_fields["n_shifts"].setValue(DEFAULT_SETTINGS["n_shifts"])
        self.map_fields["l1_enabled"].setChecked(DEFAULT_SETTINGS["l1_enabled"])
        self.map_fields["running_regressor"].setChecked(DEFAULT_SETTINGS["running_regressor"])
        for key, label in zip(MAIN_MAP_SETTINGS, ("Signal", "RF delays (s: from, to)", "Shifts (significance test)",
                                                  "L1 penalty", "Running regressor")):
            form.addRow(label, self.map_fields[key])
        hemispheres = QWidget()  # one choice per FOV of the session: right_hemisphere_fovs
        self.hemisphere_form, self.hemispheres = QFormLayout(hemispheres), {}
        self.hemisphere_form.setContentsMargins(0, 0, 0, 0)
        self.fill_hemispheres()
        form.addRow(hemispheres)
        self.map_other = {k: tuple(v.tolist()) if isinstance(v, np.ndarray) else v  # set in the popup; arrays as
                          for k, v in DEFAULT_SETTINGS.items()                    # tuples, for the JSON job
                          if k not in MAIN_MAP_SETTINGS and k != "joint_sessions"}  # that one: set by Joint map
        all_settings = QPushButton("All settings…")
        all_settings.clicked.connect(self.edit_map_settings)
        self.joint_button = QPushButton("Joint map…")  # map with other sessions of the same Suite2p run
        self.joint_button.clicked.connect(self.joint_map)
        row = QHBoxLayout()
        row.addWidget(all_settings)
        row.addWidget(self.joint_button)
        form.addRow(row)
        self.joint_label = QLabel()  # the sessions chosen with Joint map
        self.joint_label.setWordWrap(True)
        form.addRow(self.joint_label)
        form.addRow(self.action_row("Map average RF", ["map"]))
        self.show_joint()

        steps = QWidget()
        layout = QVBoxLayout(steps)
        for widget in (self.status, convert, mapper):
            layout.addWidget(widget)
        layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(steps)

        # Bottom: Stop, then the log
        self.stop = QPushButton("Stop")
        self.stop.setMinimumHeight(40)
        self.stop.clicked.connect(lambda: self.job.kill())
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(5000)
        self.log.setMaximumHeight(110)
        self.step_boxes = {"convert": convert, "map": mapper}  # greyed out when they cannot run

        bottom = QWidget()
        layout = QVBoxLayout(bottom)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)
        layout.addWidget(self.stop)
        layout.addWidget(self.log)

        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(bottom)
        split.setSizes([100, 200])  # one third sessions, two thirds status, steps and log
        self.update_controls()
        return split

    def action_row(self, text, steps):
        """A step's button and its progress bar."""
        button, bar = QPushButton(text), QProgressBar(value=0)
        button.setStyleSheet(MAIN_BUTTON)
        button.clicked.connect(lambda: self.run_steps(steps))
        self.bars[steps[0]], self.step_buttons[steps[0]] = bar, button
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(button, 1)
        layout.addWidget(bar, 2)
        return row

    def browse(self, edit):
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder", edit.text())
        if folder:
            edit.setText(folder)
            self.scan()

    # %% Sessions
    def path_values(self):
        return {key: edit.text().strip() for key, edit in self.paths.items()}

    def scan(self):
        """List the subjects of the raw folder; their dates and sessions are listed when expanded."""
        if self.path_values() == self.scanned:
            return
        self.scanned = self.path_values()
        self.tree.clear()
        self.select_session(None)
        self.converted = self.converted_sessions()
        folder = Path(self.scanned["raw"]) / MODALITY
        try:
            subjects = sorted(subfolders(folder, r".+"))
        except OSError as error:
            self.status.setText(f"<b>Cannot read {folder}</b>: {error}")
            return
        for subject in subjects:
            self.lazy_item(self.tree, subject, {"kind": "subject", "subject": subject})

    def lazy_item(self, parent, text, data):
        item = QTreeWidgetItem(parent, [text])
        item.setData(0, ROLE, data)
        item.setChildIndicatorPolicy(QTreeWidgetItem.ShowIndicator)  # children listed when expanded
        self.paint(item)
        return item

    def converted_sessions(self):
        """(subject, YYYYMMDD, number) of the sessions converted into the ONE root (with at least one FOV)."""
        root, sessions = Path(self.scanned["one_root"]), set()
        for fov in root.glob("*/*/*/alf/FOV_??"):
            subject, date, number = fov.relative_to(root).parts[:3]
            if number.isdigit():
                sessions.add((subject, date.replace("-", ""), int(number)))
        return sessions

    def paint(self, item):
        """Light green: the session, or a session of the subject or date, is converted; a file or folder of a
        converted session too. A converted session can be expanded to its folder in the ONE root."""
        data = item.data(0, ROLE)
        level = {"subject": 1, "date": 2, "session": 3, "path": 3}[data["kind"]]
        key = (data["subject"], data.get("date"), data.get("number"))[:level]
        converted = any(session[:len(key)] == key for session in self.converted)
        for column in range(self.tree.columnCount()):
            item.setBackground(column, QBrush(CONVERTED_COLOR) if converted else QBrush())
        if data["kind"] == "session":
            item.setChildIndicatorPolicy(QTreeWidgetItem.ShowIndicator if converted
                                         else QTreeWidgetItem.DontShowIndicator)
            if not converted:
                self.take_children(item)

    def take_children(self, item):
        """Remove the children of item; the item selected, if one of them, becomes item itself (the same session),
        without reselecting the session (which would reset its run selected)."""
        self.tree.blockSignals(True)
        current = self.tree.currentItem()
        while current is not None and current is not item:
            current = current.parent()
        if current is item:
            self.tree.setCurrentItem(item)
        item.takeChildren()
        self.tree.blockSignals(False)

    def repaint_tree(self):
        self.converted = self.converted_sessions()
        items, iterator = [], QTreeWidgetItemIterator(self.tree)
        while iterator.value():  # all items first: painting a session may remove its children
            items.append(iterator.value())
            iterator += 1
        for item in items:
            self.paint(item)

    def list_contents(self, item):
        """Files and folders (folders first) of a converted session's folder in the ONE root, or of one of its
        folders; listed again at each expand, as runs and plots are added."""
        data = item.data(0, ROLE)
        folder = Path(data["path"]) if data["kind"] == "path" else self.session_path(data)
        self.take_children(item)
        try:
            entries = sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name))
        except OSError as error:
            self.status.setText(f"<b>Cannot read {folder}</b>: {error}")
            entries = []
        for entry in entries:
            if entry.is_file() and is_valid(entry.name):  # an ALF dataset: "?" with its documentation
                child = DatasetItem(item, entry, self.dataset_tooltip)
            else:
                child = QTreeWidgetItem(item, [entry.name])
            child.setData(0, ROLE, {**data, "kind": "path", "path": str(entry)})
            if entry.is_dir():
                child.setChildIndicatorPolicy(QTreeWidgetItem.ShowIndicator)
            self.paint(child)
        if not entries:
            item.setChildIndicatorPolicy(QTreeWidgetItem.DontShowIndicator)

    def dataset_tooltip(self, path):
        """Tooltip of a dataset's "?": its dimensions in the file and its documentation (explain_dataset, from
        dataset_types.json of the ONE root)."""
        try:
            dimensions = file_dimensions(path)
        except (OSError, ValueError) as error:
            dimensions = f"cannot be read ({error})"
        if self.viewer.one is None:
            documentation = "No documentation: the ONE root is not indexed (no sessions.pqt)."
        else:
            printed = io.StringIO()
            try:
                with redirect_stdout(printed):
                    explain_dataset(self.viewer.one, path.name)
                documentation = inspect.cleandoc(printed.getvalue())
            except (KeyError, OSError, ValueError):
                documentation = "No documentation for this dataset in dataset_types.json of the ONE root."
        return (f"<p><b>In this file:</b> {html.escape(dimensions)}</p><hr>"
                f"<p style='white-space:pre-wrap'>{html.escape(documentation)}</p>")

    def on_expand(self, item):
        data = item.data(0, ROLE)
        if data["kind"] in ("session", "path"):
            self.list_contents(item)
            return
        if item.childCount():
            return
        folder = Path(self.scanned["raw"]) / MODALITY / data["subject"]
        try:
            if data["kind"] == "subject":
                for date in sorted(subfolders(folder, r"\d{8}")):
                    self.lazy_item(item, iso_date(date), {**data, "kind": "date", "date": date})
            else:
                for number in sorted(subfolders(folder / data["date"], r"\d+"), key=int):
                    session = QTreeWidgetItem(item, [f"{int(number):03d}"])
                    session.setData(0, ROLE, {**data, "kind": "session", "number": int(number)})
                    self.paint(session)
        except OSError as error:
            self.status.setText(f"<b>Cannot read {folder}</b>: {error}")
        if not item.childCount():
            item.setChildIndicatorPolicy(QTreeWidgetItem.DontShowIndicator)

    def session_path(self, session):
        """The session folder in the ONE root."""
        return (Path(self.scanned["one_root"]) / session["subject"] / iso_date(session["date"])
                / f"{session['number']:03d}")

    def rf_runs(self, session):
        """RF runs of a session in the ONE root: {revision: [meta.json of each FOV]}."""
        runs = {}
        for path in sorted(self.session_path(session).glob(f"alf/FOV_*/average_rf/#*#/{META_NAME}")):
            runs.setdefault(path.parent.name.strip("#"), []).append(json.loads(path.read_text()))
        return runs

    def fill_runs(self, select=None):
        """RF runs of the session selected in the run list; select: revision to select (none: no run selected)."""
        self.run_list.blockSignals(True)
        self.run_list.clear()
        self.revision_selected = None
        runs = self.rf_runs(self.session) if self.session else {}
        curated = sum(int((np.load(path) == 1).sum()) for path in
                      self.session_path(self.session).glob("alf/FOV_??/mpciROIs.mpciROITypes.npy")) if runs else 0
        for revision, metas in runs.items():
            signal = metas[0]["settings"]["signal"]
            joint = metas[0]["settings"].get("joint_sessions", [])  # joint map: the other sessions fitted
            good, significant = (sum(meta["counts"][k] for meta in metas) for k in ("good", "significant"))
            item = QTreeWidgetItem(self.run_list, [f"#{revision}#", signal, str(1 + len(joint)),
                                                   f"{good} / {significant} / {curated}"])
            item.setData(0, ROLE, revision)
            item.setTextAlignment(2, Qt.AlignCenter)
            if joint:
                item.setToolTip(2, "Fitted with " + ", ".join(joint))
            button = QPushButton("Settings")
            button.setEnabled(self.job is None)
            button.clicked.connect(lambda _, revision=revision: self.show_run_settings(revision))
            self.run_list.setItemWidget(item, 4, button)
            if revision == select:
                self.run_list.setCurrentItem(item)
                self.revision_selected = revision
        for column in range(4):
            self.run_list.resizeColumnToContents(column)
        self.run_list.blockSignals(False)

    def on_tree(self, item):
        """A session, or a file or folder below it, selects the session."""
        while item is not None and item.data(0, ROLE)["kind"] == "path":
            item = item.parent()
        if item is not None and item is self.session_item:  # still the same session: keep its run selected
            return
        data = item.data(0, ROLE) if item else None
        self.select_session(item if data and data["kind"] == "session" else None)

    def on_run(self, item):
        self.revision_selected = item.data(0, ROLE) if item else None
        self.show_run()
        self.update_controls()
        self.update_viewer()

    def keep_run_selected(self):
        """A run cannot be deselected (e.g. by Ctrl+click): the run shown stays highlighted."""
        def reselect():  # after Qt has finished the deselection, which would otherwise undo this
            item = self.run_list.currentItem()
            if item is not None and not item.isSelected():
                item.setSelected(True)
        QTimer.singleShot(0, reselect)

    def update_viewer(self, reload=False):
        """Middle and right: the session selected and its run selected (else the latest); reload: after a step."""
        signal = (self.rf_runs(self.session)[self.revision_selected][0]["settings"]["signal"]
                  if self.revision_selected else None)
        self.viewer.show(self.scanned["one_root"], self.session_path(self.session) if self.session else None,
                         self.revision_selected, signal, reload)

    def session_converted(self):
        """The session selected is converted into the ONE root (has FOVs)."""
        return self.session is not None and any(self.session_path(self.session).glob("alf/FOV_??"))

    def select_session(self, session_item):
        """Status and RF runs of the session selected; exporters detected when the session changes, unless it is
        converted (then only when Export again is ticked). A converted session fills the converter fields with the
        settings of its conversion, and its run selected (the latest) the mapper fields with those of the run."""
        changed = session_item is not self.session_item
        self.session_item = session_item
        self.session = None if session_item is None else {
            k: session_item.data(0, ROLE)[k] for k in ("subject", "date", "number")}
        runs = self.rf_runs(self.session) if self.session else {}
        self.fill_runs(max(runs) if runs else None)  # the latest run, selected and highlighted
        self.show_status()
        self.update_controls()
        self.update_viewer()
        if changed:
            self.joint = None  # joint sessions are chosen per session
            self.show_joint()
            self.hemispheres = {}  # new session: all FOVs left
            self.fill_hemispheres()
            self.force_export.setChecked(False)  # never carried over to another session
            self.conversion = self.conversion_record(self.session)
            self.show_conversion()
            self.detect_if_needed()
        self.show_run()

    def conversion_record(self, session):
        """The record of a converted session's conversion (OneConverter's alf/_fanci_conversion.meta.json); None
        when the session is not converted."""
        path = None if session is None else self.session_path(session) / CONVERSION_RECORD
        return json.loads(path.read_text(encoding="utf-8")) if path and path.is_file() else None

    def converted_batch(self):
        """The Suite2p run the session selected was converted with, as the worker lists runs; None if not converted
        (or without 2P data)."""
        mpci = self.conversion["exporters"].get("MpciExporter") if self.conversion else None
        return str(Path(mpci["settings"]["selected_batch"])) if mpci else None

    def show_conversion(self):
        """Converter fields: the settings the session selected was converted with (the Suite2p run: in show_found).
        Not converted: unchanged."""
        if not self.conversion:
            return
        exporters = {name: exporter["settings"] for name, exporter in self.conversion["exporters"].items()}
        if "MpciExporter" in exporters:
            self.mid_frame_times.setChecked(exporters["MpciExporter"]["mid_frame_times"])
        if "SparseNoiseExporter" in exporters:
            settings = exporters["SparseNoiseExporter"]
            for key in STIMULUS_KEYS:
                self.stimulus[key].setText(as_text(settings[key]))
            for colour, spin in self.stimulus_values.items():
                spin.setValue(settings["stimulus_values"][colour])
        if "WheelExporter" in exporters:
            self.encoder_counts.setValue(exporters["WheelExporter"]["encoder_counts_per_revolution"])

    def show_run(self):
        """Mapper fields, hemispheres, joint sessions and the sparse-noise shape and edges: the settings of the run
        selected (its meta.json). No run selected: unchanged."""
        if not self.revision_selected:
            return
        settings = self.rf_runs(self.session)[self.revision_selected][0]["settings"]
        sessions = []
        for label in settings.get("joint_sessions", []):  # subject/YYYY-MM-DD/NNN; not saved when there are none
            subject, date, number = label.split("/")
            sessions.append({"subject": subject, "date": date.replace("-", ""), "number": int(number)})
        self.joint = {"batch": self.converted_batch(), "sessions": sessions} if sessions else None
        self.show_joint()
        self.fill_hemispheres()  # FOVs of the joint sessions too
        values = {key: settings[key] for key in DEFAULT_SETTINGS if key not in ("joint_sessions", "force")}
        self.set_map_fields({**values, "force": DEFAULT_SETTINGS["force"]})  # force: not saved in meta.json
        shape, edges = settings["sparse_noise_shape"], settings["stimulus_edges_deg"]
        self.stimulus["sparse_noise_shape"].setText(as_text((shape["rows"], shape["columns"])))
        self.stimulus["stimulus_edges_deg"].setText(
            as_text(tuple(edges[k] for k in ("left", "right", "bottom", "top"))))

    def detect_if_needed(self):
        """Detect the exporters to convert: always for a session not converted; for a converted one, only to export it
        again (Export again ticked)."""
        if self.session is not None and self.session_converted() and not self.force_export.isChecked():
            if self.detector:
                self.detector.kill()
                self.detector = None
            self.show_found(None, "Converted. Tick “Export again” to detect the exporters and convert again.")
        else:
            self.detect()

    def show_status(self):
        if self.session is None:
            self.status.setText("Select a session.")
            return
        session = self.session
        fovs = len(list(self.session_path(session).glob("alf/FOV_??")))
        self.status.setText(f"<b>{session['subject']}/{iso_date(session['date'])}/{session['number']:03d}</b>  "
                            + (f"{fovs} FOV{'s' * (fovs != 1)}" if fovs else "not converted"))

    # %% Exporters of the selected session
    def show_found(self, found, message=""):
        """Exporters detected for the session selected (None: not detected): its Suite2p runs in the 2P group (the one
        it was converted with selected; not detected: only that one listed), and the groups of the exporters without
        data in the session greyed out; message: shown above the groups."""
        self.found = found
        self.detection.setText(message)
        self.detection.setVisible(bool(message))
        self.batch.clear()
        converted_batch = self.converted_batch()
        if found and "MpciExporter" in found:
            batches = found["MpciExporter"]["batch_list"]
            self.batch.addItems(batches)
            self.batch.setCurrentText(converted_batch if converted_batch in batches
                                      else found["MpciExporter"]["selected_batch"] or "")
        elif found is None and converted_batch:
            self.batch.addItem(converted_batch)
            self.batch.setCurrentIndex(0)  # with a placeholder text, adding an item does not select it
        for name, group in self.exporter_groups.items():
            missing = found is not None and name not in found
            group.setTitle(EXPORTER_TITLES[name] + (" (no data in this session)" if missing else ""))
            group.setEnabled(not missing)
        self.update_controls()

    def detect(self):
        if self.detector:
            self.detector.kill()
            self.detector = None
        if self.session is None:
            self.show_found(None, "Select a session.")
            return
        key = json.dumps([self.scanned, self.session])
        if key in self.detected:
            self.show_detected(self.detected[key])
            return
        self.show_found(None, "Detecting exporters…")

        def on_event(event):
            if event["event"] == "detected":
                self.detected[key] = event["exporters"]
                if json.dumps([self.scanned, self.session]) == key:
                    self.show_detected(event["exporters"])
            elif event["event"] == "error" and json.dumps([self.scanned, self.session]) == key:
                self.show_found(None, f"Detection failed: {event['message']}")

        self.detector = self.start_worker({"paths": self.scanned, "session": self.session, "steps": ["detect"]},
                                          on_event)

    def show_detected(self, exporters):
        self.show_found(exporters, "" if exporters else "No exporter found data for this session.")

    def exporter_settings(self):
        """Settings of each exporter, as set in the panel (the sparse-noise shape and edges are the job's stimulus,
        also used by mapping). No Suite2p run listed: the converter's default."""
        return {"MpciExporter": {"selected_batch": self.batch.currentText() or None,
                                 "mid_frame_times": self.mid_frame_times.isChecked()},
                "SparseNoiseExporter": {"stimulus_values": {colour: spin.value()
                                                            for colour, spin in self.stimulus_values.items()}},
                "WheelExporter": {"encoder_counts_per_revolution": self.encoder_counts.value()}}

    # %% RF-mapper settings: the fields of the panel and the popups
    def map_settings(self):
        """All RF-mapper settings: the fields of the panel, the others as last set in the popup."""
        return {**{key: field_value(key, field) for key, field in self.map_fields.items()}, **self.map_other,
                "right_hemisphere_fovs": [fov for fov, box in self.hemispheres.items() if box.isChecked()]}

    def fill_hemispheres(self):
        """A right-hemisphere checkbox per FOV of the session selected and of its joint sessions (unticked: left); kept
        for FOVs listed before. A FOV is one imaging plane in all the sessions of a joint map (same ROIs), so it has
        one checkbox, which names the sessions having it when some do not."""
        before = {fov: box.isChecked() for fov, box in self.hemispheres.items()}
        while self.hemisphere_form.rowCount():
            self.hemisphere_form.removeRow(0)
        sessions = ([self.session] + (self.joint["sessions"] if self.joint else [])) if self.session else []
        having = {}  # FOV -> sessions that have it
        for session in sessions:
            for path in self.session_path(session).glob("alf/FOV_??"):
                having.setdefault(path.name, []).append(session_label(session))
        fovs = sorted(having)
        self.hemispheres = {}
        for fov in fovs:
            text = f"{fov} in the right hemisphere"
            if len(having[fov]) < len(sessions):
                text += f" (only in {', '.join(having[fov])})"
            box = self.hemispheres[fov] = QCheckBox(text, checked=before.get(fov, False))
            self.hemisphere_form.addRow(box)
        if not fovs:
            self.hemisphere_form.addRow(QLabel("FOV hemispheres: listed once the session is converted."))

    def edit_map_settings(self):
        """Popup with all RF-mapper settings; OK sets the panel fields and keeps the others."""
        settings = self.map_settings()
        dialog = SettingsDialog(self, "RF-mapper settings",
                                {key: settings[key] for key in DEFAULT_SETTINGS if key != "joint_sessions"}, "OK")
        if dialog.exec():
            self.set_map_fields(dialog.values())

    def set_map_fields(self, values):
        """Set the RF-mapper settings: values has them all (but joint_sessions); the main ones and the hemispheres go
        to the panel, the others are kept for the popup."""
        for key, field in self.map_fields.items():
            if isinstance(field, QComboBox):
                field.setCurrentText(values[key])
            elif isinstance(field, QCheckBox):
                field.setChecked(values[key])
            elif isinstance(field, QSpinBox):
                field.setValue(values[key])
            else:
                field.setText(as_text(values[key]))
        for fov, box in self.hemispheres.items():
            box.setChecked(fov in values["right_hemisphere_fovs"])
        self.map_other = {key: value for key, value in values.items()
                          if key not in self.map_fields and key != "right_hemisphere_fovs"}  # those: in the panel

    def show_run_settings(self, revision):
        """Popup with the settings of a run (its meta.json); Run again maps with the values edited."""
        settings = dict(self.rf_runs(self.session)[revision][0]["settings"])
        shape, edges = settings.pop("sparse_noise_shape"), settings.pop("stimulus_edges_deg")
        stimulus = {"sparse_noise_shape": (shape["rows"], shape["columns"]),
                    "stimulus_edges_deg": tuple(edges[k] for k in ("left", "right", "bottom", "top"))}
        dialog = SettingsDialog(self, f"Settings of run #{revision}#", {**stimulus, **settings, "force": False},
                                "Run again", fixed=(*stimulus, "joint_sessions"))  # stimulus: that of the conversion;
        if dialog.exec():                                                       # joint sessions: those of the run
            values = dialog.values()
            if "joint_sessions" in settings:
                values["joint_sessions"] = settings["joint_sessions"]  # the list itself, not the text of its field
            self.run_steps(["map"], map_settings={k: v for k, v in values.items() if k not in stimulus},
                           stimulus={k: values[k] for k in stimulus})

    def show_joint(self):
        """The sessions chosen with Joint map, under its button; Map average RF maps them with the session selected."""
        sessions = self.joint["sessions"] if self.joint else []
        self.joint_label.setText(f"Joint map with: {', '.join(session_label(s) for s in sessions)}" if sessions
                                 else "Joint map: none (this session only)")
        self.step_buttons["map"].setText(f"Map average RF ({1 + len(sessions)} sessions)" if sessions
                                         else "Map average RF")

    def joint_map(self):
        """Joint map: the Suite2p runs holding the session selected (found by the worker, once per session), then the
        popup to choose the sessions mapped with it."""
        key = json.dumps([self.scanned, self.session])
        if key in self.batches:
            self.choose_joint_sessions(self.batches[key])
            return
        self.joint_button.setText("Finding Suite2p runs…")
        self.joint_button.setEnabled(False)

        def on_event(event):
            if event["event"] == "batches":
                self.batches[key] = event
            elif event["event"] == "error":
                self.append_log(f"ERROR (Joint map): {event['message']}")

        def on_finished(*_):
            self.batch_finder = None
            self.joint_button.setText("Joint map…")
            self.update_controls()
            if key in self.batches and json.dumps([self.scanned, self.session]) == key:
                self.choose_joint_sessions(self.batches[key])

        self.batch_finder = self.start_worker({"paths": self.scanned, "session": self.session, "steps": ["batches"]},
                                              on_event)
        self.batch_finder.finished.connect(on_finished)

    def choose_joint_sessions(self, found):
        """Popup with the sessions of a Suite2p run of the session selected. OK keeps those ticked as the joint
        sessions (Map average RF maps them with the session selected), adds their FOVs to the hemisphere choices,
        and converts those not converted yet, with the session's exporter settings and that Suite2p run."""
        if not found["batches"]:
            QMessageBox.information(self, "Joint map", "No Suite2p run holding this session was found in the "
                                                       "processed data root.")
            return
        # batch: chosen before, else in the panel, else the default
        selected = self.joint["batch"] if self.joint else self.batch.currentText() or found["selected"]
        dialog = JointMapDialog(self, found["batches"], selected, self.session, self.converted,
                                self.joint["sessions"] if self.joint else ())
        if not dialog.exec():
            return
        batch, sessions = dialog.values()
        self.joint = {"batch": batch, "sessions": sessions} if sessions else None
        self.show_joint()
        self.fill_hemispheres()
        if any((s["subject"], s["date"], s["number"]) not in self.converted for s in sessions):
            self.run_steps(["joint"])  # convert them now; their FOVs are listed when it ends

    def save_plots(self):
        """Save plots (button under the ROI plots): the figures of the ROI selected and the overlay figures of the
        run selected (PNG and SVG), into <folder chosen>/<subject>_<date>_<number>_<revision>_<FOV>_Roi<roi>/
        (single_session_plots.plot_roi_with_overlays); the ONE root is not changed."""
        fov, roi = self.viewer.selected_in_run()
        folder = QFileDialog.getExistingDirectory(self, "Save the plots of the ROI selected in", str(REPO))
        if not folder:
            return
        session = self.session
        name = (f"{session['subject']}_{iso_date(session['date'])}_{session['number']:03d}_{self.revision_selected}_"
                f"{fov.split('/')[-1]}_Roi{roi:04d}")
        self.run_steps(["plot"], plot={"output_dir": str(Path(folder) / name), "fov": fov, "roi": roi})

    # %% Running steps
    def job_settings(self, steps):
        plot_settings = {}
        if self.revision_selected:  # plots of the run selected
            signal = self.rf_runs(self.session)[self.revision_selected][0]["settings"]["signal"]
            plot_settings.update(signal=signal, revision=self.revision_selected)
        return {
            "paths": self.scanned, "session": self.session, "steps": steps,
            "stimulus": {key: field_value(key, field) for key, field in self.stimulus.items()},
            "convert": {"exporters": self.exporter_settings(), "force_export": self.force_export.isChecked()},
            "map": self.map_settings(),
            "plot": plot_settings,
        }

    def run_steps(self, steps, map_settings=None, stimulus=None, plot=None):
        """Run steps on the session selected; map_settings and stimulus replace those of the panel (Run again);
        plot: output_dir, fov and roi of Save plots. With joint sessions chosen (Joint map), "joint" converts those
        not converted (the Convert to ONE bar shows it) and "map" maps them with the session (panel settings)."""
        if self.session is None:
            self.status.setText("<b>Select a session first.</b>")
            return
        if "convert" in steps and not self.found:
            self.status.setText("<b>No exporters detected yet for this session.</b>")
            return
        path = self.session_path(self.session)
        if "convert" in steps and self.force_export.isChecked() and path.exists():
            runs = len(self.rf_runs(self.session))
            answer = QMessageBox.question(self, "Export again", f"This deletes {path}: the converted data, "
                                          f"{runs} RF run{'s' * (runs != 1)} and their plots, then converts again. "
                                          "Continue?")
            if answer != QMessageBox.Yes:
                return
        job = self.job_settings(steps)
        job["map"], job["stimulus"] = map_settings or job["map"], stimulus or job["stimulus"]
        job["plot"].update(plot or {})
        if self.joint and map_settings is None:  # Run again maps the sessions of its run, given in map_settings
            job["joint"] = self.joint
            job["map"]["joint_sessions"] = [session_label(s) for s in self.joint["sessions"]]
        self.job_started = set()
        for step in steps:
            if step in self.bars:  # Save plots has no bar
                self.bars[step].setRange(0, 1)
                self.bars[step].setValue(0)
                self.bars[step].setFormat("waiting")
        self.append_log(f"=== {' + '.join(steps)}: {self.session_path(self.session)}")
        self.job_item, self.job_steps = self.session_item, steps
        self.job = self.start_worker(job, self.on_job_event)
        self.job.finished.connect(self.on_job_finished)
        self.update_controls()

    def on_force_export(self, on):
        """Export again on a converted session needs its exporters: detect them now."""
        if on and self.session is not None and self.found is None:
            self.detect()
        self.update_controls()

    def update_controls(self):
        """Grey out what cannot run. While a step runs: everything. The converter and the mapper sections together:
        enabled once the exporters are detected (session not converted) or for a converted session; their buttons:
        Convert to ONE once the exporters are detected, Map average RF once the session is converted; Save plots when
        a ROI of the run shown is selected."""
        idle = self.job is None
        detected = idle and self.session is not None and bool(self.found)
        converted = idle and self.session_converted()
        sections = detected or converted
        self.step_boxes["convert"].setEnabled(sections)
        self.step_boxes["map"].setEnabled(sections)
        self.step_buttons["convert"].setEnabled(detected)
        self.step_buttons["map"].setEnabled(converted)
        self.joint_button.setEnabled(converted and self.batch_finder is None and self.session is not None)
        saving = not idle and self.job_steps == ["plot"]
        self.viewer.save_button.setText("Saving plots…" if saving else "Save plots…")
        self.viewer.save_button.setEnabled(converted and self.revision_selected is not None
                                           and self.viewer.selected_in_run() is not None)
        self.stop.setEnabled(not idle)
        for button in self.run_buttons():
            button.setEnabled(idle)

    def run_buttons(self):
        """The Settings buttons of the run list."""
        return [self.run_list.itemWidget(self.run_list.topLevelItem(i), 4)
                for i in range(self.run_list.topLevelItemCount())]

    def on_job_event(self, event):
        if event["event"] == "error":
            self.append_log(f"ERROR: {event['message']}")
        bar = self.bars.get(event.get("step"))
        if bar is None:  # Save plots: no bar, its output is in the log
            return
        if event["event"] == "start":
            self.job_started.add(event["step"])
            bar.setRange(0, 0)  # busy
            bar.setFormat(event["text"])
        elif event["event"] == "progress":  # total 0: a stage without counts (loading, saving): busy
            bar.setRange(0, event["total"])
            bar.setValue(event["done"])
            bar.setFormat(f"{event['text']}  %v/%m" if event["total"] else event["text"])
        elif event["event"] == "done":
            bar.setRange(0, 1)
            bar.setValue(1)
            bar.setFormat(f"done: {event['text']}")
            if event["step"] == "convert":  # green in the tree now, not when the whole job ends
                self.repaint_tree()
        elif event["event"] == "error":
            bar.setRange(0, 1)
            bar.setValue(0)
            bar.setFormat("failed")

    def on_job_finished(self, exit_code, exit_status):
        stopped = exit_status == QProcess.CrashExit
        self.append_log("=== stopped" if stopped else f"=== finished (exit code {exit_code})")
        for step in set(self.job_steps) | self.job_started:  # a joint map may also have converted
            bar = self.bars.get(step)
            if bar is not None and (bar.maximum() == 0 or bar.value() < bar.maximum()):  # busy or unfinished
                bar.setRange(0, 1)
                bar.setValue(0)
                bar.setFormat("stopped" if stopped else "not run")
        self.job = None
        if "convert" in self.job_steps:
            self.force_export.setChecked(False)  # Export again applies to one conversion
        self.repaint_tree()  # sessions converted
        if self.job_item is self.session_item:  # select the new run after mapping, else keep the selection
            runs = self.rf_runs(self.session)
            keep = self.revision_selected if self.revision_selected in runs else None
            self.fill_runs(max(runs) if runs and ("map" in self.job_steps or keep is None) else keep)
            self.fill_hemispheres()  # FOVs of a session just converted
            if "convert" in self.job_steps:
                self.conversion = self.conversion_record(self.session)  # the conversion just written
            if self.revision_selected != keep:  # a new run selected: its settings in the fields
                self.show_run()
            self.show_status()
        self.update_controls()
        self.update_viewer(reload=True)  # the ONE root changed: new FOVs, runs or plots

    def append_log(self, text):
        """Show text in the log and append it, with the time, to <ONE root>/.UIlogs/<YYYY-MM-DD>.log (one file per
        day; ONE does not index the folder), so the output of the steps is kept after the app closes."""
        self.log.appendPlainText(text)
        now = datetime.now()
        folder = Path(self.scanned["one_root"]) / ".UIlogs"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / f"{now:%Y-%m-%d}.log", "a", encoding="utf-8") as file:
                file.write(f"{now:%H:%M:%S} {text}\n")
        except OSError as error:  # e.g. ONE root not reachable: the log panel still shows the line
            self.log.appendPlainText(f"(not saved to {folder}: {error})")

    def start_worker(self, job, on_event):
        """Run worker.py with job; its lines go to the log, its events ("@@ " lines) to on_event."""
        process = QProcess(self)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        environment.insert("MPLBACKEND", "Agg")
        process.setProcessEnvironment(environment)
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.setWorkingDirectory(str(REPO))
        partial = [""]

        def read():
            lines = (partial[0] + bytes(process.readAllStandardOutput()).decode("utf-8", "replace")).split("\n")
            partial[0] = lines.pop()
            for line in lines:
                line = line.rstrip("\r")
                if line.startswith("@@ "):
                    on_event(json.loads(line[3:]))
                elif line:
                    self.append_log(line)

        process.readyReadStandardOutput.connect(read)
        process.start(sys.executable, ["-u", str(WORKER)])
        process.write(json.dumps(job).encode())
        process.closeWriteChannel()
        return process

    def closeEvent(self, event):
        for process in (self.job, self.detector, self.batch_finder):
            if process is not None:
                process.kill()
                process.waitForFinished(2000)
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)  # light also when Windows is in dark mode
    no_wheel_changes = NoWheelChanges(app)
    app.installEventFilter(no_wheel_changes)
    window = App()
    window.resize(1600, 950)
    window.show()
    sys.exit(app.exec())
