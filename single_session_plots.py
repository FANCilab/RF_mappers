"""Plots of the average receptive-field mapping of one session (ALF object _ss_averageRF, written by map_average_rf).

plot_session: plots of one RF-mapping run, each FOV on its own and all FOVs pooled, saved inside the session as the
ALF datasets _ss_averageRFFigure.<figure>.png and .svg, in
alf/FOV_XX/average_rf/figures/#<revision of the FOV's run>#/ and
alf/average_rf/figures/#<newest revision among the FOVs>#/ (all FOVs pooled).
Multi-plane sessions: one figure of each overlay per z-plane, with the ROIs of that plane, e.g. rfRoiOverlayPlane2.
"""
import shutil
from math import ceil, floor
from pathlib import Path

import numpy as np
import pandas as pd
import sparse
from matplotlib import colormaps, rcParams
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from one.alf.cache import make_parquet_db
from one.alf.io import load_object
from one.alf.path import ALFPath
from one.alf.spec import to_alf
from pycolormap_2d import ColorMap2DBremm

from utils import estimate_neuropil_lfr, explained_variance, gaussian_smooth, interp_columns, make_stim_toeplitz

rcParams["svg.fonttype"] = "none"  # SVG text stays editable text

DEFAULT_PLOT_SETTINGS = {
    "signal": "latest",            # "traces", "deconvolved", or "latest" (signal of the session's most recent run)
    "revision": "latest",          # "latest", or a revision folder name such as "2026-10-26" or "2026-10-26a"
    "azimuth_range_contra_deg": None,  # (ipsilateral, contralateral) azimuth shown, in degrees towards the FOV's
                                       # contralateral side (0 = midline), e.g. (-10, 90); None = whole screen, or
                                       # no limit on that side. Zooms coverage and RF maps; the RF ROI overlay
                                       # shows only RFs centred in this range, coloured across it
    # Plots made per FOV and for the pooled session
    "gaussian_coverage": True,     # summed Gaussian RFs over the visual field, with and without ellipses
    "rf_size": True,               # RF size of good RFs
    "explained_variance": True,    # RF explained variance, p < max_p_val vs. the rest (session: rebuilds the traces)
    "roi_overlays": True,          # ROIs on the mean image (session: neurons, filled and outlined)
    "rf_roi_overlay": True,        # neurons coloured by RF centre on the mean image; also good RFs only
    "rf_position_overlays": True,  # as rf_roi_overlay, coloured by RF azimuth and, separately, by RF elevation
    # Plots made per FOV only
    "rf_maps": True,               # one RF map per neuron
    "n_rf_maps_good": 10,          # good RFs with the highest peak/noise; None = all
    "n_rf_maps_significant": 10,   # significant but not good RFs with the highest peak/noise; None = all
    "strf": True,                  # spatio-temporal RF (one trace per stimulus square) of the same neurons as rf_maps
    "predicted_vs_actual": True,   # traces vs. model prediction: 5 best good RFs and the neuron with median EV
    "peak_time_courses": True,     # RF time course at the Gaussian centre of the 5 best good RFs
    "output_dir": None,            # None: figures inside the session (ALF datasets); a folder: <output_dir>/FOV_XX/
                                   # and <output_dir>/session/ instead (same file names), the ONE root untouched
}

# ONE loads use check_hash=False: the ONE root's index has no file hashes (stored as empty strings), and ONE would
# otherwise compute the MD5 of every file it loads to compare it with that empty hash.
META_NAME = "_ss_averageRFRun.meta.json"
RF_COLLECTION = "average_rf"  # results of a FOV: alf/FOV_XX/average_rf/#revision#/
FIGURES = "average_rf/figures"  # figures: alf/FOV_XX/average_rf/figures/ and alf/average_rf/figures/ (pooled)
SIGNALS = ("traces", "deconvolved")
SUBFIELD_NAMES = ("ON", "OFF", "ON+OFF")
# Per-neuron RF maps: negative light gray, zero white, positive green to dark green
RF_MAP_COLORS = LinearSegmentedColormap.from_list(
    "rf_map", [(0, "#b8b8b8"), (0.5, "#ffffff"), (0.83, "#00ff00"), (1, "#126d36")])
AZIMUTH_LABEL = "Azimuth (deg, contralateral > 0)"
STRF_ELLIPSE_FRACTION = 0.40  # stRF: the dotted ellipse holds this fraction of the fitted Gaussian (about 1 sigma)
POSITION_COLORS = colormaps["jet"]  # RF azimuth / elevation overlays
JOINT_GAP_S = 30  # traces of a joint map: each session starts this many s after the previous one ends


def load_runs(one, session_path, signal="latest", revision="latest"):
    """Load the RF-mapping run of each FOV of the session, chosen by signal and revision.

    Runs are the revisions of alf/FOV_XX/average_rf; the signal of each run is in its meta.json settings.
    signal: "traces" or "deconvolved" takes, in each FOV, the last revision fit to that signal; "latest" takes the
        signal of the most recently created run in the session, so that every FOV has the same signal.
    revision: "latest" considers every revision; a revision folder name only those up to that name (ONE's rule).
        FOVs without a matching run are skipped.
    Only the files of the chosen revision are loaded (ONE would fill in files missing from it, such as
    runningKernels, from older revisions). FOVs mapped as right hemisphere (meta.json stimulusCrop) are mirrored,
    so azimuth > 0 is contralateral.

    Returns (signal, runs): runs has one dict per FOV (see load_run).
    """
    if signal not in ("latest", *SIGNALS):
        raise ValueError(f'signal must be "traces", "deconvolved" or "latest", got {signal!r}')

    # meta.json of every run up to the chosen revision: {FOV collection: {revision: meta}}, revisions in order
    metas = {}
    for fov in sorted(one.list_collections(session_path, collection="alf/FOV_??")):
        collection = f"{fov}/{RF_COLLECTION}"
        revisions = sorted(one.list_revisions(session_path, collection=collection, filename=META_NAME))
        metas[fov] = {r: one.load_dataset(session_path, META_NAME, collection=collection, revision=r, check_hash=False)
                      for r in revisions if revision == "latest" or r <= revision}

    if signal == "latest":
        all_runs = [meta for fov_metas in metas.values() for meta in fov_metas.values()]
        if not all_runs:
            raise FileNotFoundError(f"No RF-mapping results in {session_path}")
        signal = max(all_runs, key=lambda meta: meta["created"])["settings"]["signal"]

    runs = []
    for fov, fov_metas in metas.items():
        matching = [r for r, meta in fov_metas.items() if meta["settings"]["signal"] == signal]
        if not matching:
            print(f"{fov}: no {signal} results up to revision {revision}; skipped")
            continue
        runs.append(load_run(one, session_path, fov, matching[-1]))
    return signal, runs


def load_run(one, session_path, fov, revision):
    """Load one RF-mapping run: the _ss_averageRF object of fov ("alf/FOV_00") / average_rf / #revision#.

    Only the files of that revision are loaded (ONE would fill in files missing from it, such as runningKernels,
    from older revisions). A FOV mapped as right hemisphere (meta.json stimulusCrop) is mirrored, so azimuth > 0 is
    contralateral.

    Returns a dict with fov, name ("FOV_00"), signal, revision, rf (the _ss_averageRF object), meta, settings (of
    the run), maps, gauss and edges (mirrored for the right hemisphere; edges are left, right, bottom, top),
    significant, good, thresholds (text for titles).
    """
    collection = f"{fov}/{RF_COLLECTION}"
    files = one.load_object(session_path, "averageRF", collection=collection, revision=revision, download_only=True,
                            check_hash=False)
    rf = load_object([f for f in files if f.revision == revision])
    meta = one.load_dataset(session_path, META_NAME, collection=collection, revision=revision, check_hash=False)
    run = meta["settings"]

    # Right hemisphere: mirror azimuth (maps columns, edges, Gaussian centre and rotation).
    maps = rf["maps"]  # [neuron x cols x rows x delays x ON/OFF]
    gauss = rf["gaussPars"].copy()  # [amplitude, x0, sigma_x, y0, sigma_y, rotation]
    edges = meta["stimulusCrop"]["edgesDeg"]
    edges = (edges["left"], edges["right"], edges["bottom"], edges["top"])
    if meta["stimulusCrop"]["hemisphere"] == "right":
        maps = maps[:, ::-1]
        edges = (-edges[1], -edges[0], edges[2], edges[3])
        gauss[:, 1] *= -1
        gauss[:, 5] *= -1

    return {
        "fov": fov, "name": fov.split("/")[-1], "signal": run["signal"], "revision": revision, "rf": rf, "meta": meta,
        "settings": run, "maps": maps, "gauss": gauss, "edges": edges,
        "significant": (rf["pValues"] < run["max_p_val"]) & (rf["explainedVariance"] > run["min_ev"]),
        "good": rf["goodRF"],
        "thresholds": (f"significant: p < {run['max_p_val']:g}, EV > {run['min_ev']:g}; "
                       f"good: peak/noise > {run['min_peak_to_noise']:g}"),
    }


def azimuth_window(edges, azimuth_range_contra):
    """Azimuth limits (left, right) shown: the screen edges, cut to (ipsilateral, contralateral) degrees if given.

    Plots are mirrored so that azimuth > 0 is contralateral, so the range applies to them directly.
    """
    left, right = edges[0], edges[1]
    if azimuth_range_contra is not None:
        ipsi, contra = azimuth_range_contra
        left = left if ipsi is None else max(left, ipsi)
        right = right if contra is None else min(right, contra)
    if left >= right:
        raise ValueError(f"azimuth_range_contra_deg {azimuth_range_contra} leaves nothing of the screen {edges[:2]}")
    return left, right


def figure_folder(collection, revision):
    """Empty figure folder <collection>/#revision#/; old figures there (e.g. RF maps of neurons no longer selected)
    are deleted."""
    folder = collection / f"#{revision}#"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    return folder


def load_fov_image(one, session_path, fov):
    """Mean images of a FOV [y, x, z-plane], each plane scaled to 0-1 (20th to 99.8th percentile); its mpciROIs masks
    and types; and the z-plane of each ROI."""
    images = one.load_dataset(session_path, "mpciMeanImage.images.npy", collection=fov, check_hash=False)[..., 0]
    rois = one.load_object(session_path, "mpciROIs", collection=fov, attribute=["masks", "mpciROITypes", "stackPos"],
                           check_hash=False)
    low, high = np.percentile(images, [20, 99.8], axis=(0, 1))
    # Single plane: 0, as Z of stackPos was the FOV number in sessions converted before multi-plane sessions existed.
    roi_planes = rois["stackPos"][:, 2] if images.shape[2] > 1 else np.zeros(len(rois["mpciROITypes"]), int)
    return np.clip((images - low) / (high - low), 0, 1), rois, roi_planes


def z_planes(images):
    """(z-plane, text for the title, suffix of the file name) of each overlay figure of a FOV's mean images
    [y, x, z-plane]; no text and suffix with a single plane."""
    if images.shape[2] == 1:
        return [(0, "", "")]
    return [(plane, f" plane {plane}", f"Plane{plane}") for plane in range(images.shape[2])]


def plot_session(one, session_path, settings):
    """Plot one RF-mapping run of the session at session_path: each FOV on its own, then all FOVs pooled.

    settings override DEFAULT_PLOT_SETTINGS. signal and revision choose the run (see load_runs). A plot made both
    per FOV and for the session has one flag for both. Thresholds (max_p_val, min_ev, min_peak_to_noise) are those
    of the run (meta.json). FOVs mapped as right hemisphere (meta.json) are mirrored, so azimuth > 0 is
    contralateral in every plot.

    Figures are saved inside the session (see the module docstring), with the revision of the run they show; plotting
    the same run again replaces them. The ONE root is re-indexed afterwards, so the figures are ONE datasets.
    With settings["output_dir"], they are saved in <output_dir>/FOV_XX/ and <output_dir>/session/ instead (emptied
    first), and the ONE root is not changed.

    Returns {FOV collection or "session": figure folder}.
    """
    settings = {**DEFAULT_PLOT_SETTINGS, **settings}
    session_path = ALFPath(session_path)
    signal, runs = load_runs(one, session_path, settings["signal"], settings["revision"])
    if not runs:
        raise FileNotFoundError(f"No {signal} results in {session_path} up to revision {settings['revision']}")

    def folder_for(collection, name, revision):
        """Empty figure folder: inside the session (collection/#revision#), or output_dir/name."""
        if settings["output_dir"] is None:
            return figure_folder(collection, revision)
        folder = Path(settings["output_dir"]) / name
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        return folder

    # %% Each FOV
    plot_folders = {}
    for r in runs:
        fov, revision, rf, meta = r["fov"], r["revision"], r["rf"], r["meta"]
        maps, gauss, edges, significant, good = r["maps"], r["gauss"], r["edges"], r["significant"], r["good"]
        thresholds = r["thresholds"]
        azimuth_limits = azimuth_window(edges, settings["azimuth_range_contra_deg"])
        by_peak_to_noise = np.argsort(-rf["peakToNoise"])  # NaN (not significant) last
        good_ranked = [n for n in by_peak_to_noise if good[n]]
        significant_ranked = [n for n in by_peak_to_noise if significant[n] and not good[n]]

        folder = folder_for(session_path / fov / FIGURES, r["name"], revision)
        title = run_title(session_path, r)
        print(f"{fov}: plotting {fov}/{RF_COLLECTION}/#{revision}# "
              f"({significant.sum()} significant, {good.sum()} good RFs) -> {folder}")

        if settings["gaussian_coverage"]:
            plot_gaussian_coverage(folder, title, thresholds, gauss, significant, good, edges, azimuth_limits)
        if settings["rf_size"]:
            plot_rf_size_histogram(folder, title, thresholds, gauss[good])
        if settings["explained_variance"]:
            plot_ev_histogram(folder, title, rf["explainedVariance"], rf["pValues"], r["settings"]["max_p_val"])
        if settings["rf_maps"] or settings["strf"]:
            for kind, neurons in (("good", good_ranked[:settings["n_rf_maps_good"]]),
                                  ("significant", significant_ranked[:settings["n_rf_maps_significant"]])):
                for n in neurons:
                    if settings["rf_maps"]:
                        plot_rf_map(folder, title, kind, n, rf, maps, gauss, edges, azimuth_limits, meta)
                    if settings["strf"]:
                        plot_strf(folder, title, kind, n, rf, maps, gauss, edges, meta)
        if settings["predicted_vs_actual"] or settings["explained_variance"]:
            # Traces as fit, rebuilt once; the stimulus EV over all samples (as in the shift test) is also pooled below.
            t_samples, z_traces, prediction, stim_prediction, starts = model_traces(one, session_path, fov, rf, meta)
            r["ev_all"] = ev_all = explained_variance(z_traces, stim_prediction)
        if settings["predicted_vs_actual"]:
            median_ev = int(np.nanargmin(np.abs(ev_all - np.nanmedian(ev_all))))
            neurons = good_ranked[:5] + ([median_ev] if median_ev not in good_ranked[:5] else [])
            for n in neurons:
                note = "neuron with median EV" if n == median_ev else "best peak/noise"
                plot_predicted_vs_actual(folder, title, note, n, rf, t_samples, z_traces, prediction, ev_all,
                                         starts, meta["inputs"].get("sessions", ()))
        if settings["peak_time_courses"] and good_ranked:
            plot_peak_time_courses(folder, title, good_ranked[:5], rf, maps, gauss, edges, meta)
        if settings["roi_overlays"] or settings["rf_roi_overlay"] or settings["rf_position_overlays"]:
            r["images"], r["rois"], r["roi_planes"] = load_fov_image(one, session_path, fov)  # also pooled below
            masks, roi_types, roi_index = r["rois"]["masks"], r["rois"]["mpciROITypes"], rf["mpciROIs"]
            for plane, plane_title, suffix in z_planes(r["images"]):
                image, in_plane = r["images"][:, :, plane], r["roi_planes"] == plane
                if settings["roi_overlays"]:
                    plot_roi_overlays(folder, title + plane_title, image, masks, np.flatnonzero(in_plane),
                                      np.flatnonzero(in_plane & (roi_types == 1)), suffix)
                plane_rfs = significant & in_plane[roi_index], good & in_plane[roi_index]
                if settings["rf_roi_overlay"]:
                    for good_only in (False, True):
                        plot_rf_roi_overlay(folder, title + plane_title, image, masks, roi_index, gauss, *plane_rfs,
                                            edges, azimuth_limits, good_only, suffix=suffix)
                if settings["rf_position_overlays"]:
                    for coordinate in ("azimuth", "elevation"):
                        for good_only in (False, True):
                            plot_rf_position_overlay(folder, title + plane_title, image, masks, roi_index, gauss,
                                                     *plane_rfs, edges, azimuth_limits, coordinate, good_only,
                                                     suffix=suffix)
        plot_folders[fov] = folder

    # %% All FOVs pooled
    folder = folder_for(session_path / "alf" / FIGURES, "session", max(r["revision"] for r in runs))
    title = (f"{session_path.session_path_short()} session {signal} ("
             + ", ".join(f"{r['name']} #{r['revision']}# {r['meta']['stimulusCrop']['hemisphere']}" for r in runs)
             + ")")
    thresholds = " | ".join(sorted({r["thresholds"] for r in runs}))  # one entry unless the runs' thresholds differ
    print(f"session: plotting {', '.join(r['name'] for r in runs)} -> {folder}")

    # Pooled RFs; the visual field spans the kept area of every FOV.
    gauss = np.vstack([r["gauss"] for r in runs])
    significant = np.concatenate([r["significant"] for r in runs])
    good = np.concatenate([r["good"] for r in runs])
    edges = (min(r["edges"][0] for r in runs), max(r["edges"][1] for r in runs),
             min(r["edges"][2] for r in runs), max(r["edges"][3] for r in runs))
    azimuth_limits = azimuth_window(edges, settings["azimuth_range_contra_deg"])

    if settings["gaussian_coverage"]:
        plot_gaussian_coverage(folder, title, thresholds, gauss, significant, good, edges, azimuth_limits)
    if settings["rf_size"]:
        plot_rf_size_line(folder, title, thresholds, gauss[good])
    if settings["explained_variance"]:
        is_significant = np.concatenate([r["rf"]["pValues"] < r["settings"]["max_p_val"] for r in runs])
        p_threshold = " / ".join(sorted({f"{r['settings']['max_p_val']:g}" for r in runs}))
        plot_ev_lines(folder, title, np.concatenate([r["ev_all"] for r in runs]), is_significant, p_threshold)
    if settings["roi_overlays"] or settings["rf_roi_overlay"] or settings["rf_position_overlays"]:
        # Mean images side by side; ROI masks and indices shifted to match.
        fov_labels, roi_offsets, coords, weights = [], [], [], []
        x_offset, roi_offset = 0, 0
        for r in runs:
            fov_labels.append((x_offset, r["images"].shape[1], r["name"]))
            roi_offsets.append(roi_offset)
            coords.append(r["rois"]["masks"].coords + np.array([[roi_offset], [0], [x_offset]]))
            weights.append(r["rois"]["masks"].data)
            x_offset += r["images"].shape[1]
            roi_offset += len(r["rois"]["mpciROITypes"])
        height = max(r["images"].shape[0] for r in runs)
        masks = sparse.COO(np.hstack(coords), np.concatenate(weights), shape=(roi_offset, height, x_offset))
        figsize = (min(24, 4 + 8 * x_offset / height), 8)
        roi_types = np.concatenate([r["rois"]["mpciROITypes"] for r in runs])
        roi_planes = np.concatenate([r["roi_planes"] for r in runs])
        roi_index = np.concatenate([r["rf"]["mpciROIs"] + offset for r, offset in zip(runs, roi_offsets)])
        for plane, plane_title, suffix in z_planes(runs[0]["images"]):  # every FOV of a session has the same planes
            mosaic, in_plane = np.zeros((height, x_offset)), roi_planes == plane
            for r, (x, width, _) in zip(runs, fov_labels):
                mosaic[:r["images"].shape[0], x:x + width] = r["images"][:, :, plane]
            if settings["roi_overlays"]:
                plot_neuron_overlays(folder, title + plane_title, mosaic, masks,
                                     np.flatnonzero(in_plane & (roi_types == 1)), fov_labels, figsize, suffix)
            plane_rfs = significant & in_plane[roi_index], good & in_plane[roi_index]
            if settings["rf_roi_overlay"]:
                for good_only in (False, True):
                    plot_rf_roi_overlay(folder, title + plane_title, mosaic, masks, roi_index, gauss, *plane_rfs,
                                        edges, azimuth_limits, good_only, fov_labels, figsize, suffix)
            if settings["rf_position_overlays"]:
                for coordinate in ("azimuth", "elevation"):
                    for good_only in (False, True):
                        plot_rf_position_overlay(folder, title + plane_title, mosaic, masks, roi_index, gauss,
                                                 *plane_rfs, edges, azimuth_limits, coordinate, good_only,
                                                 fov_labels, suffix)
    plot_folders["session"] = folder

    # Figures inside the session: re-index the ONE root so One instances created from now on find them; `one` reloads
    # its index.
    if settings["output_dir"] is None:
        make_parquet_db(one.cache_dir)
        one.load_cache()
    return plot_folders


def plot_roi_with_overlays(one, session_path, settings, fov, roi):
    """Figures of one ROI and the overlay figures of its run, saved in settings["output_dir"] (required).

    settings: signal and revision choose the run, as in plot_session. The overlay figures (roi_overlays,
    rf_roi_overlay, rf_position_overlays) of each FOV and of the pooled session are made by plot_session with its
    other figures off, in <output_dir>/FOV_XX/ and <output_dir>/session/. Then, in <output_dir>/<FOV of the ROI>/, the
    ROI's RF map and stRF (significant RF) and its trace with the model prediction (fitted neuron); fov is the FOV
    collection ("alf/FOV_00"), roi the ROI's row in its mpciROIs. Returns the output folder.
    """
    settings = {**DEFAULT_PLOT_SETTINGS, **settings}
    if not settings["output_dir"]:
        raise ValueError("plot_roi_with_overlays needs settings['output_dir']")
    plot_session(one, session_path, {**settings, "gaussian_coverage": False, "rf_size": False,
                                     "explained_variance": False, "rf_maps": False, "strf": False,
                                     "predicted_vs_actual": False, "peak_time_courses": False,
                                     "roi_overlays": True, "rf_roi_overlay": True, "rf_position_overlays": True})

    session_path = ALFPath(session_path)
    _, runs = load_runs(one, session_path, settings["signal"], settings["revision"])
    r = next((r for r in runs if r["fov"] == fov), None)
    neuron = np.flatnonzero(r["rf"]["mpciROIs"] == roi) if r else []
    if not len(neuron):
        print(f"{fov} ROI {roi}: not fitted in the run, so no figures of its own")
        return Path(settings["output_dir"])
    n, rf, meta = int(neuron[0]), r["rf"], r["meta"]
    folder, title = Path(settings["output_dir"]) / r["name"], run_title(session_path, r)
    print(f"{fov} ROI {roi}: plotting -> {folder}")
    if r["significant"][n]:
        kind = "good" if r["good"][n] else "significant"
        azimuth_limits = azimuth_window(r["edges"], settings["azimuth_range_contra_deg"])
        plot_rf_map(folder, title, kind, n, rf, r["maps"], r["gauss"], r["edges"], azimuth_limits, meta)
        plot_strf(folder, title, kind, n, rf, r["maps"], r["gauss"], r["edges"], meta)
    t_samples, z_traces, prediction, stim_prediction, starts = model_traces(one, session_path, fov, rf, meta)
    plot_predicted_vs_actual(folder, title, "selected ROI", n, rf, t_samples, z_traces, prediction,
                             explained_variance(z_traces, stim_prediction), starts, meta["inputs"].get("sessions", ()))
    return Path(settings["output_dir"])


def run_title(session_path, r):
    """Title of a FOV's run: session, FOV, signal, revision and hemisphere."""
    return (f"{session_path.session_path_short()} {r['name']} {r['signal']} #{r['revision']}# "
            f"({r['meta']['stimulusCrop']['hemisphere']} hemisphere)")


def save(fig, folder, figure):
    """Save fig as the ALF datasets folder/_ss_averageRFFigure.<figure>.png and .svg."""
    for extension in ("png", "svg"):
        fig.savefig(folder / to_alf("averageRFFigure", figure, extension, namespace="ss"), dpi=200)


def chosen_rf(rf, maps, n):
    """RF of neuron n in its chosen subfield, sign-corrected so the peak is positive [cols x rows x delays]."""
    subfield, signs = rf["bestSubfields"][n], rf["subfieldSigns"][n]
    on, off = maps[n, ..., 0], -maps[n, ..., 1]  # OFF flipped: positive = driven by black
    if subfield == 0:
        return on * signs[0]
    if subfield == 1:
        return off * signs[1]
    return (on * signs[0] + off * signs[1]) / 2


def draw_ellipses(ax, gauss, **style):
    """2-sigma ellipses of Gaussians [amplitude, x0, sigma_x, y0, sigma_y, rotation]."""
    t = np.linspace(0, 2 * np.pi, 100)
    for _, x0, sx, y0, sy, rotation in gauss:
        u, v = 2 * sx * np.cos(t), 2 * sy * np.sin(t)
        ax.plot(x0 + u * np.cos(rotation) - v * np.sin(rotation),
                y0 + u * np.sin(rotation) + v * np.cos(rotation), **style)


def plot_gaussian_coverage(folder, title, thresholds, gauss, significant, good, edges, azimuth_limits):
    """1. Each RF as its Gaussian (amplitude 1, cut at 2 sigma), summed over the visual field.

    Top row with the 2-sigma ellipses, bottom row the same without; azimuth_limits zooms the x axis.
    """
    left, right, bottom, top = edges
    azimuth, elevation = np.meshgrid(np.linspace(left, right, 500), np.linspace(bottom, top, 250))

    def coverage(neurons):
        total = np.zeros_like(azimuth)
        for _, x0, sx, y0, sy, rotation in gauss[neurons]:
            if sx <= 0 or sy <= 0:
                continue
            dx, dy = azimuth - x0, elevation - y0
            u = (dx * np.cos(rotation) + dy * np.sin(rotation)) / sx
            v = (-dx * np.sin(rotation) + dy * np.cos(rotation)) / sy
            total += np.where(u ** 2 + v ** 2 <= 4, np.exp(-(u ** 2 + v ** 2) / 2), 0)
        return total

    panels = [(f"Good RFs (n = {good.sum()})", good), (f"All significant RFs (n = {significant.sum()})", significant)]
    coverages = [coverage(neurons) for _, neurons in panels]
    vmax = max(c.max() for c in coverages) or 1

    fig = Figure(figsize=(14, 8), layout="constrained")
    for row, with_ellipses in zip(fig.subplots(2, 2), (True, False)):
        for ax, (name, neurons), c in zip(row, panels, coverages):
            image = ax.imshow(c, origin="lower", extent=edges, cmap="viridis", vmin=0, vmax=vmax)
            if with_ellipses:
                draw_ellipses(ax, gauss[neurons & ~good], color="#dddddd", linestyle="--", linewidth=0.8)
                draw_ellipses(ax, gauss[neurons & good], color="white", linewidth=1.1)
                if neurons is significant:
                    name += "; dashed: not good"
            ax.axvline(0, color="#333333", linewidth=0.75)
            ax.axhline(0, color="#333333", linewidth=0.75)
            ax.set(xlim=azimuth_limits, ylim=(bottom, top), xlabel=AZIMUTH_LABEL, ylabel="Elevation (deg)",
                   title=name if with_ellipses else f"{name}, no ellipses")
            fig.colorbar(image, ax=ax, label="Summed Gaussian RFs")
    fig.suptitle(f"{title}: Gaussian RF coverage\n{thresholds}")
    save(fig, folder, "gaussianCoverage")


def plot_rf_size_histogram(folder, title, thresholds, gauss_good):
    """2. RF size of good RFs: (|sigma_x| + |sigma_y|) / 2, 2-degree bins."""
    size = (np.abs(gauss_good[:, 2]) + np.abs(gauss_good[:, 4])) / 2
    fig = Figure(figsize=(6.4, 6.4), layout="constrained")
    ax = fig.subplots()
    if size.size:
        ax.hist(size, bins=np.arange(0, size.max() + 2, 2), color="0.75", edgecolor="0.45")
        ax.axvline(size.mean(), color="black", linewidth=2, label="mean")
        ax.legend(frameon=False)
        stats = f"n = {size.size}\nmean = {size.mean():.2f} deg\nmedian = {np.median(size):.2f} deg"
    else:
        stats = "n = 0: no good RFs"
    ax.text(0.98, 0.95, stats, transform=ax.transAxes, ha="right", va="top")
    ax.set(xlabel="RF size (deg) = (|sigma_x| + |sigma_y|) / 2", ylabel="Number of neurons")
    ax.set_title(f"{title}: good-RF size\n{thresholds}", fontsize=9)
    save(fig, folder, "rfSizeHistogram")


def plot_ev_histogram(folder, title, ev, p_values, max_p_val):
    """3. Cross-validated RF explained variance, p < max_p_val vs. the rest, each in % of its group."""
    fitted = ~np.isnan(ev)
    groups = [(f"p < {max_p_val:g}", fitted & (p_values < max_p_val), "-"),
              (f"p >= {max_p_val:g}", fitted & (p_values >= max_p_val), "--")]
    bins = np.linspace(ev[fitted].min(), ev[fitted].max(), 40)
    fig = Figure(figsize=(6.4, 6.4), layout="constrained")
    ax = fig.subplots()
    for name, neurons, linestyle in groups:
        if neurons.any():
            ax.hist(ev[neurons], bins=bins, weights=np.full(neurons.sum(), 100 / neurons.sum()), histtype="step",
                    color="0.35", linestyle=linestyle, linewidth=1.5, label=f"{name} (n = {neurons.sum()})")
    ax.axvline(ev[fitted].mean(), color="black", linewidth=2, label="mean, all neurons")
    ax.legend(frameon=False)
    ax.set(xlabel="Cross-validated RF explained variance", ylabel="Neurons (% of group)")
    ax.set_title(f"{title}\nRF explained variance", fontsize=9)
    save(fig, folder, "evHistogram")


def plot_rf_map(folder, title, kind, n, rf, maps, gauss, edges, azimuth_limits, meta):
    """4. RF of neuron n in its chosen subfield at its optimal delay, with the 2-sigma Gaussian ellipse.

    kind ("good" or "significant") and the ROI name the figure, e.g. rfMapGoodRoi0012. azimuth_limits zooms the x axis.
    """
    delay = rf["optimalDelays"][n]
    frame = chosen_rf(rf, maps, n)[:, :, delay]  # [cols x rows]
    peak = np.nanmax(np.abs(frame))
    roi = rf["mpciROIs"][n]
    shown_aspect = (azimuth_limits[1] - azimuth_limits[0]) / (edges[3] - edges[2])  # width / height in degrees
    fig = Figure(figsize=(min(9, 2.5 + 3.4 * shown_aspect), 4.5), layout="constrained")  # narrower when zoomed
    ax = fig.subplots()
    image = ax.imshow(frame.T, origin="lower", extent=edges, cmap=RF_MAP_COLORS,
                      norm=TwoSlopeNorm(vmin=-peak, vcenter=0, vmax=peak))
    draw_ellipses(ax, gauss[[n]], color="black", linewidth=1.5)
    ax.set(xlim=azimuth_limits, ylim=edges[2:], xlabel=AZIMUTH_LABEL, ylabel="Elevation (deg)")
    fig.colorbar(image, ax=ax, label="RF amplitude (sign-corrected)")
    ax.set_title(f"{title}\nROI {roi} | {SUBFIELD_NAMES[rf['bestSubfields'][n]]} | "
                 f"delay {meta['rfDelays'][delay]:.3f} s | EV {rf['explainedVariance'][n]:.3f}, "
                 f"p {rf['pValues'][n]:.3f}, peak/noise {rf['peakToNoise'][n]:.2f}", fontsize=9)
    save(fig, folder, f"rfMap{kind.capitalize()}Roi{roi:04d}")


def strf_traces(rf, maps, gauss, edges, delays, n):
    """Spatio-temporal RF of neuron n laid out on the stimulus screen: one trace per stimulus square, at its position.

    Each trace is the RF over delays after the square appears (chosen subfield, sign-corrected so the peak is
    positive; never-stimulated squares are 0). The delays span 80% of the square's width and the largest |RF| 45% of
    its height. Also used by the app (UIApp/viewer.py).
    Returns a dict: traces, a list of (x, y, inside) per square, inside when the square's centre lies in the ellipse
    holding STRF_ELLIPSE_FRACTION of the fitted Gaussian; ellipse (x, y); x_span (deg spanned by the delays), y_scale
    (deg per RF unit), peak (largest |RF|), row_height (deg).
    """
    strf = np.nan_to_num(chosen_rf(rf, maps, n))  # [cols x rows x delays]
    n_cols, n_rows = strf.shape[:2]
    left, right, bottom, top = edges
    col_width, row_height = (right - left) / n_cols, (top - bottom) / n_rows
    col_centres = left + (np.arange(n_cols) + 0.5) * col_width
    row_centres = bottom + (np.arange(n_rows) + 0.5) * row_height

    # Ellipse holding STRF_ELLIPSE_FRACTION of the Gaussian: Mahalanobis radius r with 1 - exp(-r^2 / 2) = fraction
    _, x0, sx, y0, sy, rotation = gauss[n]
    radius = np.sqrt(-2 * np.log(1 - STRF_ELLIPSE_FRACTION))
    t = np.linspace(0, 2 * np.pi, 200)
    u, v = radius * sx * np.cos(t), radius * sy * np.sin(t)
    ellipse = x0 + u * np.cos(rotation) - v * np.sin(rotation), y0 + u * np.sin(rotation) + v * np.cos(rotation)

    delays = np.asarray(delays)
    fraction = (delays - delays[0]) / ((delays[-1] - delays[0]) or 1)
    peak = np.abs(strf).max() or 1
    x_span, y_scale = 0.8 * col_width, 0.45 * row_height / peak
    traces = []
    for col in range(n_cols):
        for row in range(n_rows):
            dx, dy = col_centres[col] - x0, row_centres[row] - y0
            a = (dx * np.cos(rotation) + dy * np.sin(rotation)) / sx
            b = (-dx * np.sin(rotation) + dy * np.cos(rotation)) / sy
            traces.append((col_centres[col] - x_span / 2 + x_span * fraction,
                           row_centres[row] + y_scale * strf[col, row],
                           sx > 0 and sy > 0 and a ** 2 + b ** 2 <= radius ** 2))
    return {"traces": traces, "ellipse": ellipse, "x_span": x_span, "y_scale": y_scale, "peak": peak,
            "row_height": row_height}


def plot_strf(folder, title, kind, n, rf, maps, gauss, edges, meta):
    """4b. Spatio-temporal RF of neuron n over the whole stimulus screen: one trace per stimulus square (see
    strf_traces), thick for the squares inside the dotted ellipse (STRF_ELLIPSE_FRACTION of the fitted Gaussian).

    Scale bars of 0.5 s and half the largest |RF| below the bottom row. kind ("good" or "significant") and the ROI
    name the figure, e.g. stRFGoodRoi0012.
    """
    left, right, bottom, top = edges
    delays = np.asarray(meta["rfDelays"])
    layout = strf_traces(rf, maps, gauss, edges, delays, n)
    roi = rf["mpciROIs"][n]
    strip = 0.7 * layout["row_height"]  # room for the scale bars below the bottom row
    fig = Figure(figsize=(min(18, 2.5 + 4.2 * (right - left) / (top - bottom + strip)), 5.2), layout="constrained")
    ax = fig.subplots()
    for x, y, inside in layout["traces"]:
        ax.plot(x, y, color="black", linewidth=2.2 if inside else 0.7)
    ax.plot(*layout["ellipse"], color="#1a9641", linestyle=":", linewidth=2)

    # Scale bars: 0.5 s and half the largest |RF|, at the right end of the strip
    peak, x_span = layout["peak"], layout["x_span"]
    bar_x, bar_y = right - 0.1 * x_span, bottom - 0.8 * strip
    bar_t = 0.5 / ((delays[-1] - delays[0]) or 1) * x_span
    ax.plot([bar_x - bar_t, bar_x], [bar_y, bar_y], color="black", linewidth=1.5)
    ax.text(bar_x - bar_t - 0.1 * x_span, bar_y, "0.5 s", ha="right", va="center", fontsize=8)
    ax.plot([bar_x, bar_x], [bar_y, bar_y + layout["y_scale"] * peak / 2], color="black", linewidth=1.5)
    ax.text(bar_x, bar_y + layout["y_scale"] * peak / 2 + 0.05 * layout["row_height"], f"{peak / 2:.3g}",
            ha="right", va="bottom", fontsize=8)
    ax.set(xlim=(left, right), ylim=(bottom - strip, top), aspect="equal", xlabel=AZIMUTH_LABEL,
           ylabel="Elevation (deg)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"{title}\nROI {roi} | {SUBFIELD_NAMES[rf['bestSubfields'][n]]} | RF over delays "
                 f"{delays[0]:.1f}-{delays[-1]:.1f} s, one trace per square | EV {rf['explainedVariance'][n]:.3f}, "
                 f"p {rf['pValues'][n]:.3f}, peak/noise {rf['peakToNoise'][n]:.2f} | dotted ellipse: "
                 f"{STRF_ELLIPSE_FRACTION:.0%} of the Gaussian", fontsize=9)
    save(fig, folder, f"stRF{kind.capitalize()}Roi{roi:04d}")


def model_traces(one, session_path, fov, rf, meta):
    """Rebuild the traces the run was fit to and the model's prediction of them.

    Repeats the stimulus and steps 1-2 of map_average_rf with the run's settings (meta.json), so it must be kept in
    step with that code; the rebuilt neurons are checked against the saved mpciROIs. A joint map (settings
    joint_sessions) is rebuilt from each of its sessions, stacked in the order of the fit.
    Returns t_samples, z_traces [samples x neurons], prediction (stimulus + running model), stim_prediction
    (stimulus part only) and session_starts (time in t_samples where each session starts). Each session keeps its
    own clock, shifted to start JOINT_GAP_S after the previous one ends. Never-stimulated predictors have NaN
    coefficients in maps and are left out.
    """
    run = meta["settings"]
    n_rows, n_cols = run["sparse_noise_shape"]["rows"], run["sparse_noise_shape"]["columns"]
    session_path = ALFPath(session_path)
    sessions = [session_path] + [ALFPath(one.cache_dir) / s for s in run.get("joint_sessions", [])]
    kept_pixels = np.zeros((n_cols, n_rows), bool)
    kept_pixels[np.ix_(meta["stimulusCrop"]["keptColumns"], meta["stimulusCrop"]["keptRows"])] = True

    # Stimulus and step 1a: design [time x (delays * kept pixels)] of each session; RF delays of the first
    stimuli = []
    for s in sessions:
        t_stim = one.load_dataset(s, "_ibl_passiveRFM.times.npy", collection="alf", check_hash=False)
        raw_path = one.load_dataset(s, "_iblrig_RFMapStim.raw.bin", collection="raw_passive_data", check_hash=False)
        frames = np.fromfile(raw_path, dtype=np.int8).reshape(len(t_stim), n_cols, n_rows)
        stimuli.append((t_stim, np.select([frames == -1, frames == 0], [-1.0, 1.0], 0.0)))  # [frame x cols x rows]
    frame_dt = np.median(np.diff(stimuli[0][0]))
    rf_time_limits = run["rf_time_limits"]
    rf_bins = np.arange(floor(rf_time_limits[0] / frame_dt), ceil(rf_time_limits[1] / frame_dt) + 1)
    designs = [make_stim_toeplitz(frames, t_stim, rf_bins) for t_stim, frames in stimuli]
    kept_predictors = np.tile(kept_pixels.ravel(), len(rf_bins))
    if run["running_regressor"]:
        model_dt = np.median(np.diff(designs[0][1]))
        run_time_limits = run["run_time_limits"]
        run_bins = np.arange(floor(run_time_limits[0] / model_dt), ceil(run_time_limits[1] / model_dt) + 1)

    rois = one.load_object(session_path, "mpciROIs", collection=fov, attribute="mpciROITypes", check_hash=False)
    chosen = rois.mpciROITypes == 1  # neurons as map_average_rf chooses them: curated; traces: non-zero F everywhere
    roi_index = rf["mpciROIs"]
    z_parts, design_parts, run_parts, time_parts, session_starts = [], [], [], [], []
    for s, (t_stim, _), (toeplitz, t_toeplitz) in zip(sessions, stimuli, designs):
        # Step 1b: running design [time x lags]
        if run["running_regressor"]:
            wheel = one.load_object(s, "wheel", collection="alf", check_hash=False)
            speed = np.interp(t_toeplitz, wheel.timestamps, np.abs(wheel.velocity), left=np.nan, right=np.nan)
            speed = (speed - np.nanmean(speed)) / np.nanstd(speed, ddof=1)
            running = np.zeros((len(speed), len(run_bins)))
            for r, lag in enumerate(run_bins):
                source = np.arange(len(speed)) + lag
                inside = (source >= 0) & (source < len(speed))
                running[inside, r] = speed[source[inside]]
            running = np.nan_to_num(running)
        else:
            running = np.zeros((len(t_toeplitz), 0))

        # Step 2: calcium traces of the run's neurons (checked below)
        mpci = one.load_object(s, "mpci", collection=fov, check_hash=False)
        for key in ("ROIActivityF", "ROINeuropilActivityF", "ROIActivityDeconvolved"):
            mpci[key] = mpci[key].reshape(len(mpci.times), -1)  # ONE loads a single-ROI column as a vector
        if run["signal"] == "traces":
            chosen &= mpci.ROIActivityF.any(0)
            F = gaussian_smooth(mpci.ROIActivityF[:, roi_index].astype(float), run["smoothing_sigma"])
            Fneu = gaussian_smooth(mpci.ROINeuropilActivityF[:, roi_index].astype(float), run["smoothing_sigma"])
            ca_traces = estimate_neuropil_lfr(F, Fneu)
            if run["high_pass_s"]:
                window = round(run["high_pass_s"] / np.median(np.diff(mpci.times)))
                ca_traces -= pd.DataFrame(ca_traces).rolling(window, center=True, min_periods=1).median().to_numpy()
        else:
            ca_traces = mpci.ROIActivityDeconvolved[:, roi_index].astype(float)
            if run["deconv_smoothing_sigma"]:
                ca_traces = gaussian_smooth(ca_traces, run["deconv_smoothing_sigma"])
        # Multi-plane: each ROI timed by its own plane and line, if the run was (runs made before that have no entry)
        roi_delays = 0
        if meta["inputs"].get("timeshift"):
            timeshift = one.load_dataset(s, "mpciStack.timeshift.npy", collection=fov, check_hash=False)
            roi_y, roi_x, roi_z = one.load_dataset(s, "mpciROIs.stackPos.npy", collection=fov,
                                                   check_hash=False)[roi_index].T
            roi_delays = timeshift[roi_y, roi_x, roi_z]
        in_window = (mpci.times > t_stim[0] - run["padding"]) & (mpci.times < t_stim[-1] + run["padding"])
        ca_traces = interp_columns(mpci.times[in_window], ca_traces[in_window], t_toeplitz, roi_delays)
        z_traces = (ca_traces - np.nanmean(ca_traces, 0)) / np.nanstd(ca_traces, 0, ddof=1)
        valid = ~np.isnan(z_traces).all(1)
        z_parts.append(z_traces[valid])
        design_parts.append(toeplitz[np.ix_(valid, kept_predictors)])
        run_parts.append(running[valid])
        times = t_toeplitz[valid]
        shift = time_parts[-1][-1] + JOINT_GAP_S - times[0] if time_parts else 0.0  # after the previous session
        time_parts.append(times + shift)
        session_starts.append(times[0] + shift)

    if not np.array_equal(np.flatnonzero(chosen), roi_index):
        raise ValueError(f"{fov}: rebuilt neurons differ from the run's mpciROIs; data or code changed since the run")
    z_traces, design, run_design = np.vstack(z_parts), np.vstack(design_parts), np.vstack(run_parts)
    t_samples = np.concatenate(time_parts)
    few_nans = np.isnan(z_traces).mean(0) <= run["max_nan_fraction"]
    z_traces[:, few_nans] = np.nan_to_num(z_traces[:, few_nans])
    blank = (design == 0).all(1)
    z_traces, design, run_design, t_samples = z_traces[~blank], design[~blank], run_design[~blank], t_samples[~blank]
    stim = np.hstack([np.clip(design, 0, None), np.clip(design, None, 0)])
    stim = (stim - stim.mean()) / stim.std(ddof=1)
    if run["running_regressor"] and run_design.std(ddof=1) > 0:
        run_design = (run_design - run_design.mean()) / run_design.std(ddof=1)

    # Prediction: maps [neuron x cols x rows x delays x ON/OFF] back to coefficients [predictors x neurons]
    coefficients = rf["maps"].transpose(0, 4, 3, 1, 2).reshape(len(roi_index), -1).T
    fitted = ~np.isnan(rf["explainedVariance"])
    stim_prediction = np.full(z_traces.shape, np.nan)
    stim_prediction[:, fitted] = stim @ np.nan_to_num(coefficients[:, fitted])
    prediction = stim_prediction.copy()
    if run["running_regressor"]:
        prediction[:, fitted] += run_design @ rf["runningKernels"][fitted].T
    return t_samples, z_traces, prediction, stim_prediction, session_starts


def plot_predicted_vs_actual(folder, title, note, n, rf, t_samples, z_traces, prediction, ev_all,
                             session_starts=(), sessions=()):
    """5. Calcium trace the model was fit to and the model's prediction, over the whole recording; a joint map: its
    sessions one after another, each start marked with the session's name."""
    roi = rf["mpciROIs"][n]
    fig = Figure(figsize=(13, 4.8), layout="constrained")
    ax = fig.subplots()
    ax.plot(t_samples, z_traces[:, n], linewidth=0.8, label="trace (z-scored, as fit)")
    ax.plot(t_samples, prediction[:, n], linewidth=1.1, label="model prediction")
    if len(session_starts) > 1:
        for start, name in zip(session_starts, sessions):
            ax.axvline(start, color="k", linestyle="--", linewidth=0.8)
            ax.annotate(name, (start, 1), xycoords=("data", "axes fraction"), xytext=(3, -3),
                        textcoords="offset points", va="top", fontsize=8)
    ax.legend(frameon=False, loc="upper right")
    ax.set(xlabel="Time (s)", ylabel="z-scored activity")
    ax.set_title(f"{title}\nROI {roi} ({note}) | EV {ev_all[n]:.3f} all samples, {rf['explainedVariance'][n]:.3f} "
                 f"cross-validated | p {rf['pValues'][n]:.3f} | peak/noise {rf['peakToNoise'][n]:.2f}", fontsize=9)
    save(fig, folder, f"predictedVsActualRoi{roi:04d}")


def plot_peak_time_courses(folder, title, neurons, rf, maps, gauss, edges, meta):
    """6. ON, OFF (sign-flipped) and chosen RF over delays, at the stimulus pixel nearest the Gaussian centre."""
    left, right, bottom, top = edges
    n_cols, n_rows = maps.shape[1:3]
    col_centres = left + (np.arange(n_cols) + 0.5) * (right - left) / n_cols
    row_centres = bottom + (np.arange(n_rows) + 0.5) * (top - bottom) / n_rows
    delays = meta["rfDelays"]

    fig = Figure(figsize=(9.5, 2.6 * len(neurons)), layout="constrained")
    axes = np.atleast_1d(fig.subplots(len(neurons), 1, sharex=True))
    for ax, n in zip(axes, neurons):
        x0, y0 = gauss[n, 1], gauss[n, 3]
        col, row = np.argmin(np.abs(col_centres - x0)), np.argmin(np.abs(row_centres - y0))
        ax.plot(delays, maps[n, col, row, :, 0], alpha=0.5, label="ON")
        ax.plot(delays, -maps[n, col, row, :, 1], alpha=0.5, label="OFF (sign-flipped)")
        ax.plot(delays, chosen_rf(rf, maps, n)[col, row], linewidth=2,
                label=f"chosen ({SUBFIELD_NAMES[rf['bestSubfields'][n]]}, sign-corrected)")
        ax.axhline(0, color="black", linewidth=0.7, alpha=0.5)
        ax.set_ylabel("RF amplitude")
        ax.set_title(f"ROI {rf['mpciROIs'][n]}: centre ({x0:.1f} az, {y0:.1f} el), "
                     f"peak/noise {rf['peakToNoise'][n]:.2f}", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, ncol=3)
    axes[-1].set_xlabel("Delay after stimulus (s)")
    fig.suptitle(f"{title}\nRF time course at the Gaussian centre, best good RFs")
    save(fig, folder, "peakTimeCourses")


def roi_pixels(masks, roi):
    """(y, x) pixels of one ROI from the sparse masks [roi x y x x]."""
    in_roi = masks.coords[0] == roi
    return masks.coords[1][in_roi], masks.coords[2][in_roi]


def plot_roi_overlays(folder, title, image, masks, all_rois, neurons, suffix=""):
    """7. All ROIs and the curated neurons (mpciROITypes == 1) in green on the mean image. suffix: added to the name
    of the saved figure, as in the other overlays (see z_planes)."""
    fig = Figure(figsize=(16, 8), layout="constrained")
    for ax, (name, rois) in zip(fig.subplots(1, 2), [("All ROIs", all_rois), ("Neurons", neurons)]):
        layer = np.zeros((*image.shape, 4))
        for roi in rois:
            y, x = roi_pixels(masks, roi)
            layer[y, x] = (0, 1, 0, 0.3)
        ax.imshow(image, cmap="gray")
        ax.imshow(layer)
        ax.set_title(f"{name} (n = {len(rois)})")
        ax.set_axis_off()
    fig.suptitle(f"{title}: ROIs")
    save(fig, folder, "roiOverlays" + suffix)


def draw_outline(ax, y, x, color, linewidth=1):
    """Outline of the ROI with pixels (y, x)."""
    footprint = np.zeros((np.ptp(y) + 3, np.ptp(x) + 3))
    footprint[y - y.min() + 1, x - x.min() + 1] = 1
    ax.contour(np.arange(x.min() - 1, x.max() + 2), np.arange(y.min() - 1, y.max() + 2), footprint,
               levels=[0.5], colors=[color], linewidths=linewidth)


def label_fovs(ax, fov_labels):
    """FOV names above the images of a mosaic, with a line between images; fov_labels: (x offset, width, name)."""
    for x_offset, width, name in fov_labels:
        ax.text(x_offset + width / 2, -5, name, ha="center", va="bottom")
        if x_offset > 0:
            ax.axvline(x_offset - 0.5, color="black", linewidth=1)


def plot_rf_roi_overlay(folder, title, image, masks, roi_index, gauss, significant, good, edges, azimuth_limits,
                        good_only=False, fov_labels=(), figsize=(14, 8), suffix=""):
    """8. Neurons coloured by Gaussian RF centre (2D colour map): good RFs filled, other significant RFs outlined.

    good_only: only the good RFs (saved as rfRoiOverlayGood). Only RFs centred within azimuth_limits (the shown
    azimuth) are drawn, and the colour map spans azimuth_limits by the screen's elevation.
    Also used for the session mosaic (session plot 3): fov_labels names the FOV images in it (see label_fovs).
    """
    bottom, top = edges[2], edges[3]
    colormap = ColorMap2DBremm(range_x=(float(azimuth_limits[0]), float(azimuth_limits[1])),
                               range_y=(float(bottom), float(top)))
    good, shown = rfs_shown(gauss, significant, good, azimuth_limits, good_only)
    fig = Figure(figsize=figsize, layout="constrained")
    ax, ax_legend = fig.subplots(1, 2, width_ratios=[3, 1.3])
    neurons = np.flatnonzero(shown)
    colors = [colormap(gauss[n, 1], gauss[n, 3]) / 255 for n in neurons]
    draw_rf_rois(ax, image, masks, roi_index, neurons, good, colors, good_only, fov_labels)

    # Legend: the colour map over the shown visual field (stored as [x, y, RGB]) with the RF centres.
    ax_legend.imshow(colormap.get_cmap_data().transpose(1, 0, 2), origin="lower", extent=(*azimuth_limits, bottom, top),
                     aspect="auto")
    others = shown & ~good
    ax_legend.scatter(gauss[others, 1], gauss[others, 3], s=20, facecolors="none", edgecolors="black")
    ax_legend.scatter(gauss[good, 1], gauss[good, 3], s=20, color="black")
    ax_legend.set(xlim=azimuth_limits, ylim=(bottom, top), xlabel=AZIMUTH_LABEL, ylabel="Elevation (deg)",
                  title="RF centre colour", box_aspect=(top - bottom) / (azimuth_limits[1] - azimuth_limits[0]))
    if tuple(azimuth_limits) != tuple(edges[:2]):
        ax_legend.set_title(f"RF centre colour\nonly RFs centred within\nazimuth {azimuth_limits[0]:g} to "
                            f"{azimuth_limits[1]:g} deg")
    fig.suptitle(f"{title}: neurons coloured by RF centre" + (", good RFs only" if good_only else ""))
    save(fig, folder, ("rfRoiOverlayGood" if good_only else "rfRoiOverlay") + suffix)


def rfs_shown(gauss, significant, good, azimuth_limits, good_only):
    """RF overlays: (good, shown) neurons, both only those with the RF centred within azimuth_limits."""
    inside = (gauss[:, 1] >= azimuth_limits[0]) & (gauss[:, 1] <= azimuth_limits[1])
    good = good & inside
    return good, good if good_only else significant & inside


def draw_rf_rois(ax, image, masks, roi_index, neurons, good, colors, good_only, fov_labels):
    """RF overlays: neurons on the mean image, each in its colour (RGB); good RFs filled, the others outlined."""
    layer = np.zeros((*image.shape, 4))
    for n, color in zip(neurons, colors):
        y, x = roi_pixels(masks, roi_index[n])
        if good[n]:
            layer[y, x] = (*color, 1)
        else:
            draw_outline(ax, y, x, color)
    ax.imshow(image, cmap="gray")
    ax.imshow(layer)
    label_fovs(ax, fov_labels)
    n_good = good[neurons].sum()
    if good_only:
        name = f"Good RFs (n = {n_good})"
    else:
        name = f"Filled: good RFs (n = {n_good})\noutlined: other significant RFs (n = {len(neurons) - n_good})"
    ax.set_title(name, pad=18 if fov_labels else None)  # room for FOV names
    ax.set_axis_off()


def plot_rf_position_overlay(folder, title, image, masks, roi_index, gauss, significant, good, edges, azimuth_limits,
                             coordinate, good_only=False, fov_labels=(), suffix=""):
    """9. Neurons coloured by the azimuth or the elevation (coordinate) of their Gaussian RF centre: good RFs filled,
    other significant RFs outlined.

    As plot_rf_roi_overlay: good_only shows only the good RFs, only RFs centred within azimuth_limits are drawn, and
    fov_labels names the FOV images of the session mosaic. The colour scale spans azimuth_limits (azimuth) or the
    screen's elevation. The figure is sized to the image. Saved as rfAzimuthOverlay, rfElevationOverlay (+ "Good"
    for good_only).
    """
    column, limits, label = {"azimuth": (1, azimuth_limits, AZIMUTH_LABEL),
                             "elevation": (3, edges[2:], "Elevation (deg)")}[coordinate]
    norm = Normalize(*limits)
    good, shown = rfs_shown(gauss, significant, good, azimuth_limits, good_only)
    neurons = np.flatnonzero(shown)
    aspect = image.shape[1] / image.shape[0]
    image_height = min(8, 20 / aspect)  # inches; wide mosaics get shorter
    fig = Figure(figsize=(max(7, image_height * aspect + 2.5), image_height + 1.6), layout="constrained")
    ax = fig.subplots()
    draw_rf_rois(ax, image, masks, roi_index, neurons, good, POSITION_COLORS(norm(gauss[neurons, column]))[:, :3],
                 good_only, fov_labels)
    fig.colorbar(ScalarMappable(norm, POSITION_COLORS), ax=ax, label=f"RF centre {label[0].lower()}{label[1:]}",
                 shrink=0.8)
    note = (f"; only RFs centred within azimuth {azimuth_limits[0]:g} to {azimuth_limits[1]:g} deg"
            if tuple(azimuth_limits) != tuple(edges[:2]) else "")
    fig.suptitle(f"{title}\nneurons coloured by RF {coordinate}" + (", good RFs only" if good_only else "") + note,
                 fontsize=10)
    save(fig, folder, f"rf{coordinate.capitalize()}Overlay" + ("Good" if good_only else "") + suffix)


# %% Session plots (all FOVs pooled), used by plot_session

def plot_rf_size_line(folder, title, thresholds, gauss_good):
    """Session 4. RF size of good RFs, (|sigma_x| + |sigma_y|) / 2, as counts per 2-degree bin."""
    size = (np.abs(gauss_good[:, 2]) + np.abs(gauss_good[:, 4])) / 2
    fig = Figure(figsize=(6.4, 6.4), layout="constrained")
    ax = fig.subplots()
    if size.size:
        counts, bin_edges = np.histogram(size, bins=np.arange(0, size.max() + 2, 2))
        ax.plot((bin_edges[:-1] + bin_edges[1:]) / 2, counts, color="0.45", linewidth=1.8)
        ax.axvline(size.mean(), color="black", linewidth=2, label="mean")
        ax.legend(frameon=False)
        stats = f"n = {size.size}\nmean = {size.mean():.2f} deg\nmedian = {np.median(size):.2f} deg"
    else:
        stats = "n = 0: no good RFs"
    ax.text(0.98, 0.95, stats, transform=ax.transAxes, ha="right", va="top")
    ax.set(xlabel="RF size (deg) = (|sigma_x| + |sigma_y|) / 2", ylabel="Number of neurons")
    ax.set_title(f"{title}\ngood-RF size, {thresholds}", fontsize=8)
    save(fig, folder, "rfSize")


def plot_ev_lines(folder, title, ev, is_significant, p_threshold):
    """Session 5. Stimulus explained variance over all samples (as in the shift test), p below vs. above
    threshold, each in % of its group per bin."""
    fitted = ~np.isnan(ev)
    bins = np.linspace(ev[fitted].min(), ev[fitted].max(), 40)
    centres = (bins[:-1] + bins[1:]) / 2
    fig = Figure(figsize=(6.4, 6.4), layout="constrained")
    ax = fig.subplots()
    for name, neurons, linestyle in [(f"p < {p_threshold}", fitted & is_significant, "-"),
                                     (f"p >= {p_threshold}", fitted & ~is_significant, "--")]:
        if neurons.any():
            counts, _ = np.histogram(ev[neurons], bins=bins)
            ax.plot(centres, 100 * counts / neurons.sum(), color="0.35", linestyle=linestyle, linewidth=1.8,
                    label=f"{name} (n = {neurons.sum()})")
    ax.axvline(ev[fitted].mean(), color="black", linewidth=2, label="mean, all neurons")
    ax.legend(frameon=False)
    ax.set(xlabel="Stimulus explained variance, all samples (as in the shift test)", ylabel="Neurons (% of group)")
    ax.set_title(f"{title}\nRF explained variance", fontsize=8)
    save(fig, folder, "evLines")


def plot_neuron_overlays(folder, title, image, masks, neurons, fov_labels, figsize, suffix=""):
    """Session 2. Curated neurons on the mean images of all FOVs: filled (top) and outlined (bottom)."""
    fig = Figure(figsize=(figsize[0], 2 * figsize[1]), layout="constrained")
    ax_filled, ax_outlined = fig.subplots(2, 1)
    layer = np.zeros((*image.shape, 4))
    for roi in neurons:
        y, x = roi_pixels(masks, roi)
        layer[y, x] = (0, 1, 0, 0.5)
        draw_outline(ax_outlined, y, x, "#00ff00", linewidth=0.7)
    for ax, name in [(ax_filled, "filled"), (ax_outlined, "outlined")]:
        ax.imshow(image, cmap="gray")
        label_fovs(ax, fov_labels)
        ax.set_title(f"Neurons (n = {len(neurons)}), {name}", pad=18)
        ax.set_axis_off()
    ax_filled.imshow(layer)
    fig.suptitle(f"{title}: neurons")
    save(fig, folder, "neuronOverlays" + suffix)
