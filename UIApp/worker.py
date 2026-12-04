"""Runs the steps of the RF-mapping app in its own process, so the app stays responsive and can stop them.

Reads a job (JSON) from stdin: paths (raw, processed, one_root), session (subject, date YYYYMMDD, number), steps
(["detect"], ["batches"], ["joint"], or any of "convert", "map" in that order, or ["plot"]: save the plots of a ROI)
and the settings of each step. Joint sessions (job "joint": the Suite2p batch and the sessions; map settings
joint_sessions) not yet in the ONE root are converted with the exporters and settings of the session selected: by
the "joint" step, when they are chosen, and again if needed before a joint map.
Prints the output of the backends (OneConverter, mapAverageRF, single_session_plots); lines starting with "@@ "
are events for the app, as JSON: start, progress, done (per step), detected (exporters of the session and their
settings), batches (Suite2p runs holding the session, with their sessions), error. Progress of mapping (per FOV and
stage) comes from the lines the mapper prints and the functions it calls (see watching); the mapper itself is not
changed for it.
"""
import json
import logging
import re
import shutil
import sys
import time
import traceback
import warnings
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the project's modules

MODALITY = "2P"  # raw and processed sessions are in <root>/2P/<subject>/<YYYYMMDD>/<n>


def emit(event, **fields):
    """Event line for the app."""
    sys.__stdout__.write("@@ " + json.dumps({"event": event, **fields}, default=str) + "\n")
    sys.__stdout__.flush()


class LineWatcher:
    """stdout that passes the text on and calls on_line with each complete line (progress of the backends)."""

    def __init__(self):
        self.on_line, self.partial = None, ""

    def write(self, text):
        sys.__stdout__.write(text)
        lines = (self.partial + text).split("\n")
        self.partial = lines.pop()
        for line in lines:
            if self.on_line:
                self.on_line(line.strip())
        return len(text)

    def flush(self):
        sys.__stdout__.flush()


def converter(job):
    from OneConverter import OneSessionConverter
    session, paths = job["session"], job["paths"]
    return OneSessionConverter(MODALITY, session["subject"], session["date"], session["number"],
                               raw_data_root=paths["raw"], processed_data_root=paths["processed"],
                               one_root=paths["one_root"])


def session_path(job):
    """The session folder in the ONE root: subject/YYYY-MM-DD/NNN."""
    session, date = job["session"], job["session"]["date"]
    return (Path(job["paths"]["one_root"]) / session["subject"] / f"{date[:4]}-{date[4:6]}-{date[6:]}"
            / f"{session['number']:03d}")


def exporter_settings(job):
    """Exporters that find data for the session: {exporter: {setting: value}}."""
    return {type(e).__name__: {key: getattr(e, key) for key in e.settings} for e in converter(job).exporters}


def detect(job):
    """Exporters that find data for the session, with their settings."""
    emit("detected", session=job["session"], exporters=exporter_settings(job))


def session_key(data_path):
    """(subject, YYYYMMDD, number) of a raw session folder <...>/2P/<subject>/<YYYYMMDD>/<n> (as OneConverter reads
    Suite2p's data_path)."""
    parts = [part for part in str(data_path).replace("\\", "/").split("/") if part]
    i = max(i for i, part in enumerate(parts) if part.casefold() == MODALITY.casefold())
    return parts[i + 1], parts[i + 2].replace("-", ""), int(parts[i + 3])


def batches(job):
    """Suite2p runs (batches) that hold the session, as OneConverter finds them, each with the sessions it holds
    (its db.npy data_path, in order), and the batch OneConverter selects by default."""
    import numpy as np
    settings = exporter_settings(job).get("MpciExporter", {})
    folder = Path(job["paths"]["processed"]) / MODALITY / job["session"]["subject"]
    found = {}
    for batch in settings.get("batch_list", []):
        data_paths = np.load(folder / batch / "db.npy", allow_pickle=True).item()["data_path"]
        data_paths = [data_paths] if isinstance(data_paths, (str, Path)) else data_paths
        found[str(batch)] = [dict(zip(("subject", "date", "number"), session_key(p))) for p in data_paths]
    selected = settings.get("selected_batch")
    emit("batches", session=job["session"], batches=found, selected=None if selected is None else str(selected))


def convert_joint(job):
    """Convert the joint sessions not yet in the ONE root (no FOV), with the exporters and settings of the session
    selected (those of the panel; for a converted session, as detected for it) and its Suite2p batch."""
    chosen = job["convert"]["exporters"] or {
        name: {key: value for key, value in settings.items() if key != "batch_list"}
        for name, settings in exporter_settings(job).items()}
    chosen = {name: {**settings, "selected_batch": job["joint"]["batch"]} if name == "MpciExporter" else settings
              for name, settings in chosen.items()}
    for session in job["joint"]["sessions"]:
        joint = {**job, "session": session, "convert": {"exporters": chosen, "force_export": False}}
        if not any(session_path(joint).glob("alf/FOV_??")):
            convert(joint)


def convert(job):
    session = job["session"]
    emit("start", step="convert", text=f"converting {session['subject']}/{session['date']}/{session['number']}")
    session = converter(job)
    chosen = job["convert"]["exporters"]  # {exporter: {setting: value}}, ticked exporters only
    session.exporters[:] = [e for e in session.exporters if type(e).__name__ in chosen]
    for exporter in session.exporters:
        for key, value in {**chosen[type(exporter).__name__], **job["stimulus"]}.items():
            if key in exporter.settings:
                setattr(exporter, key, Path(value) if key == "selected_batch" and value else value)
    path = session_path(job)
    if job["convert"]["force_export"] and path.exists():  # export again: from scratch, without RF runs and plots
        if path.parent.parent.parent != Path(job["paths"]["one_root"]):
            raise ValueError(f"Not a session folder of the ONE root, not deleted: {path}")
        shutil.rmtree(path)
        print(f"Deleted {path} (converted data, RF runs and plots)")
    written = session.export(force_export=job["convert"]["force_export"])
    emit("done", step="convert", text=f"{len(written)} files written" if written else "already converted")


@contextmanager
def watching(*hooks):
    """Inside the block, each call of module.name, for the hooks (module, name, before, after), first calls
    before(*args) and then after(result, *args) (either may be None). The backends are not changed: their progress
    is read from the functions they call, which are restored afterwards."""
    originals = [(module, name, getattr(module, name)) for module, name, _, _ in hooks]

    def wrap(function, before, after):
        def call(*args, **kwargs):
            if before:
                before(*args)
            result = function(*args, **kwargs)
            if after:
                after(result, *args)
            return result
        return call

    for (module, name, before, after), (_, _, function) in zip(hooks, originals):
        setattr(module, name, wrap(function, before, after))
    try:
        yield
    finally:
        for module, name, function in originals:
            setattr(module, name, function)


class Progress:
    """Progress events of one step: done of total with a text, at most every 0.15 s unless forced."""

    def __init__(self, step):
        self.step, self.done, self.total, self.text, self.sent = step, 0, 0, "", 0.0

    def set(self, done=None, total=None, text=None, force=False):
        self.done = self.done if done is None else done
        self.total = self.total if total is None else total
        self.text = self.text if text is None else text
        if force or time.monotonic() - self.sent > 0.15:
            self.sent = time.monotonic()
            emit("progress", step=self.step, done=min(self.done, self.total), total=self.total,  # total 0: busy
                 text=self.text)


def map_rf(one, job, watcher):
    """Map the session's RFs; returns the revision written (or, for FOVs skipped, the newest one found).

    Progress per FOV and stage: fitting (cross-validated and final fits, counted as calls of fit; with L1 also the
    shift test's fits), shift test (one EV per neuron, counted as calls of explained_variance in utils.shift_test),
    Gaussian fits (one per significant RF); stages start at the lines map_average_rf prints."""
    import mapAverageRF
    import utils
    path = session_path(job)
    fovs = [fov.split("/")[-1] for fov in sorted(one.list_collections(path, collection="alf/FOV_??"))]
    if not fovs:
        raise FileNotFoundError(f"No FOVs in {path}: convert the session first")
    settings = {**mapAverageRF.DEFAULT_SETTINGS, **job["stimulus"], **job["map"]}
    n_lambdas = len(settings["lambdas"])
    combos = (n_lambdas * (n_lambdas if settings["running_regressor"] else 1)
              * (len(settings["l1_lambdas"]) if settings["l1_enabled"] else 1))
    progress, state = Progress("map"), {"fov": 0, "stage": "loading", "neurons": 0}

    def stage(name, total):
        state["stage"] = name
        fov = state["fov"]
        progress.set(0, total, f"{fovs[min(fov, len(fovs) - 1)]} ({min(fov + 1, len(fovs))}/{len(fovs)}): {name}",
                     force=True)

    def count(name):
        if state["stage"] == name:
            progress.set(progress.done + 1)

    def on_line(line):
        if match := re.match(r"alf/(FOV_\d+): (\d+) neurons", line):
            state["fov"], state["neurons"] = fovs.index(match[1]), int(match[2])
            stage("fitting", combos * (settings["cross_folds"] + 1)  # at most one final fit per combination
                  + (state["neurons"] if settings["l1_enabled"] else 0))  # L1: the shift test fits each neuron
        elif match := re.match(r"alf/FOV_\d+: (\d+) of \d+ neurons have a significant RF", line):
            stage("Gaussian fits", int(match[1]))
        elif match := re.match(r"alf/(FOV_\d+): (saved results|results with the same settings)", line):
            state["fov"] = fovs.index(match[1]) + 1
            stage("loading" if state["fov"] < len(fovs) else "saving", 0)

    watcher.on_line = on_line
    stage("loading", 0)
    with watching((mapAverageRF, "fit", None, lambda *_: count("fitting")),
                  (mapAverageRF, "shift_test", lambda *_: stage("shift test", state["neurons"]), None),
                  (utils, "explained_variance", None, lambda *_: count("shift test")),
                  (mapAverageRF, "fit_2d_gauss_rf", None, lambda *_: count("Gaussian fits"))):
        results = mapAverageRF.map_average_rf(one, path, settings)
    revision = max(meta_path.parent.name.strip("#") for meta_path in results.values())
    emit("done", step="map", text=f"#{revision}#")
    return revision


def save_plots(one, job):
    """Save plots: the overlay figures of the run selected and the figures of the ROI selected (job["plot"]: signal,
    revision, fov, roi, output_dir), see single_session_plots.plot_roi_with_overlays."""
    from single_session_plots import plot_roi_with_overlays
    settings = job["plot"]
    emit("start", step="plot", text="saving plots")
    folder = plot_roi_with_overlays(one, session_path(job), settings, settings["fov"], settings["roi"])
    print(f"Plots saved in {folder}")
    emit("done", step="plot", text=str(folder))


def main():
    job = json.loads(sys.stdin.read())
    logging.getLogger("one").setLevel(logging.ERROR)
    from one.alf.exceptions import ALFWarning
    warnings.filterwarnings("ignore", category=ALFWarning)
    watcher = sys.stdout = LineWatcher()

    step = None
    try:
        if job["steps"] == ["detect"]:
            detect(job)
            return
        if job["steps"] == ["batches"]:
            batches(job)
            return
        one = None
        for step in job["steps"]:
            if step == "convert":
                convert(job)
                continue
            if step in ("joint", "map") and job.get("joint"):  # joint sessions: converted when chosen (and if still
                step, mapping = "convert", step == "map"           # needed, before mapping them)
                convert_joint(job)
                step = "map" if mapping else "joint"
            if step == "joint":
                continue
            if one is None:  # after the conversion; mapping first indexes the ONE root as it is now, saving plots
                from one.alf.cache import make_parquet_db  # (into a folder outside it) leaves it untouched
                from one.api import One
                if step == "map":
                    make_parquet_db(job["paths"]["one_root"])
                one = One(job["paths"]["one_root"], mode="local")
            if step == "map":
                map_rf(one, job, watcher)
            elif step == "plot":
                save_plots(one, job)
    except Exception as error:
        traceback.print_exc(file=sys.__stdout__)
        emit("error", step=step, message=f"{type(error).__name__}: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
