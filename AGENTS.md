This project is for running Receptive Field mapping algorithm on 2P data
Do not modify any code outside this project
We load our data using standard ibl loader ../ONE/ 
Our data is produced by the converter with documentation existing as docstring inside ../OneConverter/exporters/ which is adherent to IBL One standard which has further documentation at "../OneConverter/IBL documentation/"


## Setup from scratch on another machine

### Repo dependencies

All repos sit side by side in one parent folder (paths in this file and in the code are relative to it):

```
<parent folder>/
├── <this repo>/               this project, cloned from https://github.com/FANCilab/RF_mappers (any folder name)
│   └── .venv/                 Python environment created by the setup below (git-ignored)
├── ONE/                       https://github.com/int-brain-lab/ONE  (tested at 636d76f, ONE-api 3.6.1)
└── OneConverter/              https://github.com/FANCilab/OneConverter  (tested at 3569831)
```

ONE and OneConverter are installed as editable packages (`pip install -e`), so edits or `git pull` in those checkouts take effect without reinstalling. OneConverter imports `one`, so install ONE first.

### Python dependencies

Python >= 3.10 (ONE's minimum); tested with Python 3.14.5. Direct imports of this project, with tested versions:

| Package | Tested | Used by |
|---|---|---|
| ONE-api (from ../ONE) | 3.6.1 | loading data, ALF paths, re-indexing (brings pandas, pyarrow, iblutil) |
| OneConverter (from ../OneConverter) | 0.1.0 | conversion, `update_dataset_types`, `explain_dataset` |
| numpy | 2.3.5 | everywhere |
| scipy | 1.17.1 | mapAverageRF.py, utils.py |
| statsmodels | 0.15.0 | utils.py (neuropil LFR fit) |
| pylops | 2.8.0 | utils.py (L1 fit) |
| pyproximal | 0.13.0 | utils.py (L1 fit, FISTA) |
| sparse | 0.18.0 | single_session_plots.py, OneConverter |
| matplotlib | 3.10.9 | plotting modules, notebook |
| pycolormap-2d | 1.1.7 | plotting modules (import name `pycolormap_2d`) |
| ipykernel | 7.4.0 | running the notebook |

### Install

Needs git and Python >= 3.10 on the PATH. In PowerShell, from inside this repo (already cloned); the other repos go next to it, the venv inside it:

```
git clone https://github.com/int-brain-lab/ONE ../ONE
git clone https://github.com/FANCilab/OneConverter.git ../OneConverter
python -m venv .venv
.venv/Scripts/Activate.ps1        # Linux/macOS: source .venv/bin/activate
python -m pip install -e ../ONE
python -m pip install -e ../OneConverter
python -m pip install numpy scipy statsmodels pylops pyproximal sparse matplotlib pycolormap-2d ipykernel
python -m ipykernel install --user --name rfmap --display-name "Python (rfmap)"
python -c "import one.api, OneConverter, mapAverageRF, single_session_plots, grouped_session_plots; print('imports ok')"
```

If Windows blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\activate.bat` from cmd. In VS Code / Jupyter pick the `.venv` interpreter or the `Python (rfmap)` kernel. In a new terminal, activate the venv again before running anything.

### Check and run

From inside this repo (the project's modules `utils`, `mapAverageRF`, `single_session_plots` and `grouped_session_plots` are imported from the current folder, not installed):

```
python main.py                 # convert NM023/20260428/1 into ./ExampleRoot, map and plot its RFs there; group plots into ./ExamplePlots
```

or open `RF_mapping_tutorial.ipynb` with the rfmap kernel (writes to ./ExampleRoot and ./ExamplePlots).

- Conversion reads raw and Suite2p data from the lab NAS (`//10.233.25.135/FANCiNAS1/Data` and `/Processed`), so the machine must be on the lab network with that share accessible. Without it, copy an already converted ONE root (e.g. `ExampleRoot/`) and skip the conversion cells/lines; mapping and plotting only need the ONE root.
- The notebook hard-codes the RF revisions `2026-10-27` and `2026-10-27a` (the dates it was first run). A fresh run writes revisions named after the run date, so update those strings.
- Use `n_shifts=5` for test runs; 500 for results.

### Desktop app (UIApp/)

`UIApp/app.py` is a desktop app for the same steps: pick a raw session, convert it to ONE, map its RFs, browse the runs (FOV images and ROI masks, RF, stRF, coverage, RF centres, predicted trace of the selected ROI) and save the plots of a ROI. It needs everything above plus:

| Package | Tested | Used by |
|---|---|---|
| PySide6-Essentials | 6.12.1 | the app's windows (Qt) |
| pyqtgraph | 0.14.0 | the app's images and plots |

Install them into the same venv (activated, from inside this repo). `sparse` must stay at 0.18.0: 0.19 cannot read the ROI masks (`mpciROIs.masks.sparse_npz`).

```
python -m pip install PySide6-Essentials pyqtgraph "sparse==0.18.0"
python -c "import PySide6, pyqtgraph; print('UI imports ok')"
```

Run it with the venv activated (from any folder; the app finds the project's modules itself):

```
python UIApp/app.py
```

- The paths at the top left default to the lab NAS (raw and processed) and `./MOsRoot` (ONE root); change them there. The session tree lists the raw sessions (`<raw>/2P/<subject>/<YYYYMMDD>/<n>`); green ones are already converted into the ONE root.
- Conversion and mapping run in a separate process (`UIApp/worker.py`, started with the same Python), so the app stays responsive and Stop ends them; their output goes to the log at the bottom left, which is also saved, with the time of each line, in `<ONE root>/.UIlogs/<YYYY-MM-DD>.log`.
- Selecting a converted session fills the converter fields with the settings it was converted with (OneConverter's record, `alf/_fanci_conversion.meta.json`); selecting an RF run fills the mapper fields, the hemispheres, the joint sessions and the sparse-noise shape and edges with those of the run (its `_ss_averageRFRun.meta.json`).
- The app is always light, also when Windows is in dark mode. The mouse wheel scrolls the panels and never changes a setting (spin boxes and drop-downs change only by typing, clicking or the arrow keys).
- Save plots writes the selected ROI's figures and the overlay figures (PNG and SVG) into a folder you choose, not into the ONE root.