# app_developer.md — pcm-qar desktop app code guide

This file describes the desktop app. It must always match the repository. For the scientific engine it calls, see [coreengine_developer.md](coreengine_developer.md).

## 1. What the app does

The app is a **thin front-end over the engine**: every number it shows comes from `pcm_qar.pipeline`, and there is no scientific logic in `gui/`. It has exactly two operations, in two tabs:

```
Calibration tab:  preview image -> enter score -> collect (image, score) pairs -> calibrate_pairs -> weights.json + calibration_meta.json (user data folder)
Assessment tab:   input directory + output directory + optional "Restore bad images (DeBCR)" -> sort_session -> <output>/<timestamp>_sorted/{good,bad,restored,scores.csv}
```

Architecture (text diagram):

```
User
  |
  v
MainWindow (QTabWidget: CalibrationTab | AssessmentTab)      GUI thread: widgets only
  |
  v
CalibrateWorker / SortWorker (QThread)                       worker threads: signals only
  |
  v
pcm_qar.pipeline  ->  calibrate.calibrate_pairs
                      sorting.sort_session / validate_sort_paths
                      environment.restore_status / ensure_restore_model
  |
  v
engine (numpy/Pillow metrics, scoring, DeBCR restore)
```

`gui/storage.py` (pure Python, no Qt) is called by the tabs/workers to find where the GUI calibration lives. Workers never touch widgets; results travel back only through `progress`/`log`/`done`/`failed` signals.

## 2. Stack and libraries

| Library | Where used | Why | Version |
|---|---|---|---|
| Python | everything | stdlib only besides the rows below (`pathlib`, `json`, `tempfile`, `datetime` in the GUI) | `>=3.9,<3.11` (same range as the engine, because TensorFlow 2.11 caps it) |
| PySide6 (Qt 6) | `gui/` only, imported lazily | the toolkit: mature cross-platform widgets, `QThread`+signals for background work, `QFileDialog`/`QDesktopServices` for picking/opening folders. Chosen over Tkinter (weak tables/layout control) and over PyQt (GPL/commercial licensing friction for redistribution) | `>=6.6,<6.9` (core dependency; 6.8.3 tested, wheels verified for Python 3.9/3.10 on Linux and Windows) |
| platformdirs | `gui/storage.py` | correct per-OS user data folder (`user_data_dir("pcm-qar")`) without hand-rolling platform paths | `>=4,<5` (core dependency) |
| numpy, Pillow | via the engine (`loader.py`) | image loading for previews comes from the engine loader, so preview formats are exactly the engine formats | pinned by the engine (`==1.23.5`, `==11.3.0`) |
| pytest-qt | `tests/gui/` only, extra `dev` | builds widgets and waits for signals in tests, headless via the offscreen platform | `>=4.3,<5` |
| build | release job / locally, not a runtime dependency | builds the sdist and wheel (`python -m build`) for PyPI | latest at release time (installed by the release workflow) |
| twine | release job / locally, not a runtime dependency | checks distribution metadata before upload (`twine check`) | latest at release time (installed by the release workflow) |

PySide6 is a normal dependency on purpose: one `uv tool install` / `pipx install` gives the whole app. The GUI is imported lazily (the CLI imports `pcm_qar.gui.app` only inside the `gui` command), so `pcm-qar calibrate|score|sort|check|setup` keep working even if Qt cannot load. No PyInstaller, no `.exe`, no macOS bundle: users start the app from a terminal with `pcm-qar-gui` (or `pcm-qar gui`).

## 3. Repository tree and purpose of each file

```
pcm-qar/
├── pyproject.toml            package metadata, dependencies (incl. PySide6, platformdirs), extras (restore, dev), console scripts `pcm-qar` + gui-script `pcm-qar-gui`
├── MANIFEST.in               sdist only: both developer docs, README, LICENSE, tests/*.py
├── LICENSE                   MIT license text
├── README.md                 user guide (install incl. desktop app, calibrate, sort, troubleshooting)
├── coreengine_developer.md   engine code guide
├── app_developer.md          this file
├── .github/workflows/
│   ├── ci.yml                push/PR: ubuntu+windows x Python 3.9/3.10, install .[dev], version/check/self-test/pytest (offscreen)
│   └── release.yml           tags v*: build, twine check, publish to PyPI by trusted publishing (no tokens)
├── .gitignore                ignores caches, egg-info, venvs, weights.json, *_sorted/
├── examples/demo/            10 demo images + ratings (used by README quick start and GUI tests)
├── src/pcm_qar/
│   ├── ...                   engine modules (see coreengine_developer.md section 3)
│   ├── pipeline.py           public engine API shared by CLI and GUI
│   └── gui/
│       ├── __init__.py       package docstring only; must not import Qt (importing the package must stay cheap/safe)
│       ├── __main__.py       `python -m pcm_qar.gui` entry: `from .app import main; main()`
│       ├── app.py            `main(argv)` (incl. `--self-test`) and `MainWindow`: two tabs, calibrated->banner wiring, other-tab disabling while busy, close confirmation + worker wait
│       ├── storage.py        pure-Python calibration location: calibration_dir/weights_path/meta_path/load_info/save_info/is_calibrated, atomic meta write; no Qt, no science
│       ├── workers.py        CalibrateWorker/SortWorker (QThread): progress/log/done/failed signals, engine calls only, ensure_restore_model before a restored sort; no widget access
│       ├── imageview.py      ImageView (QLabel): engine-loader pixels, percentile stretch for display, aspect-ratio resize, "Cannot read image" placeholder; no scoring/calibration maths
│       ├── calibration_tab.py  queue/preview, score spinbox + Add (Enter works), rated table (select/remove/clear), counter, Calibrate button rules, result box; calls CalibrateWorker + storage.save_info
│       └── assessment_tab.py   banner (+version-mismatch warning), input/output pickers, restoration checkbox, Run/progress/log/summary, "Open output folder"; calls SortWorker
└── tests/
    ├── ...                   engine tests (see coreengine_developer.md)
    └── gui/
        ├── conftest.py       sets QT_QPA_PLATFORM=offscreen before Qt use; autouse fixture redirects gui.storage to tmp_path
        ├── test_gui_smoke.py   two tabs + title, ImageView formats (16-bit TIFF, 8-bit BMP, colour PNG, corrupt), CalibrateWorker == calibrate_pairs, close-during-run safety
        ├── test_storage.py   save/load/atomic meta, corrupt meta -> None, is_calibrated
        ├── test_calibration_tab.py  Calibrate disabled below 9 / identical scores, replace+remove+clear, demo end-to-end == CLI weights (1e-9)
        └── test_assessment_tab.py   Run disabled without calibration, restore box disabled when unavailable (monkeypatched), output-inside-input rejected, demo split == CLI (good 1 / bad 9)
```

File by file — what each GUI/workflow file is for, and what it must not contain:

| File | For | Must not contain |
|---|---|---|
| `gui/__init__.py` | package marker/docstring | imports of Qt or submodules (keeps `import pcm_qar.gui` side-effect free) |
| `gui/__main__.py` | `python -m pcm_qar.gui` | logic (delegates to `app.main`) |
| `gui/app.py` | `QApplication`, `MainWindow`, `--self-test`, tab wiring, close handling | engine calls, scoring, file-format code |
| `gui/storage.py` | where the GUI calibration lives; reading/writing the JSON sidecar | Qt, metric/scoring maths, anything that touches the DeBCR `weights/` folder |
| `gui/workers.py` | running `calibrate_pairs`/`sort_session`/`ensure_restore_model` on threads and reporting via signals | widget access, `print`, file-dialog or message-box code |
| `gui/imageview.py` | showing one image well (engine loader + display stretch) | the scientific loader's min-size rules (preview only), any metric computation |
| `gui/calibration_tab.py` | collecting ratings and driving `CalibrateWorker` | the fitting maths (that is `calibrate_pairs`), writing weights itself (the engine saves them) |
| `gui/assessment_tab.py` | folders, restoration choice, driving `SortWorker`, showing the summary | its own sorting/restoring logic (that is `sort_session`), a threshold control (engine default 7 is used) |
| `tests/gui/conftest.py` | offscreen Qt + storage redirection for every GUI test | test cases themselves |
| `tests/gui/test_*.py` | widget/worker/storage behaviour (see tree) | writes to the real user data folder, a real display, the `restore` extra (restoration cases monkeypatch `restore_status`) |
| `.github/workflows/ci.yml` | CI matrix and steps | the `restore` extra (keeps CI fast; TensorFlow is ~2 GB) |
| `.github/workflows/release.yml` | tag-triggered PyPI publish by trusted publishing | API tokens or any `secrets.*` reference |

## 4. Data flow

### Calibration

1. "Open image(s)…" (multi-select) queues the files; the first unrated one is previewed in `ImageView` with its file name.
2. The user types a score (0–10, one decimal, step 0.5) and presses Add (or Enter in the spinbox). The pair is stored in the rated list — re-adding a path replaces its score — and the next queued image is previewed automatically. Selecting a table row previews that image (and loads its score into the spinbox); Remove deletes the row; Clear empties queue and list.
3. "Calibrate" is enabled only with at least 9 rated images whose scores are not all equal. Clicking it starts `CalibrateWorker` with the pairs and `storage.weights_path()`; the tab controls are disabled while it runs and `busy_changed` disables the Assessment tab.
4. The worker calls `pipeline.calibrate_pairs(pairs, out_path)`, which fits and saves `weights.json` at the storage path. Progress/warnings/skipped images are reported through signals.
5. On success the tab calls `storage.save_info(result)` (atomic sidecar write), shows RMSE/MAE/Spearman/weights/warnings in the read-only result box, and emits `calibrated`, which refreshes the Assessment banner. Errors are shown in a message box and in the result box.

### Assessment

1. The banner shows `storage.load_info()` ("Calibrated on `<date>`, `<n>` images, v`<version>`", or "No calibration yet: use the Calibration tab"); a stored version different from the installed package adds a recalibration recommendation line.
2. The user picks an input directory and an output directory. The app forms the real target `<output>/<YYYY-MM-DD_HH-MM-SS>_sorted` (with `_2`, `_3` … on a clash, the same naming as the CLI) and calls `pipeline.validate_sort_paths(input, target)` before starting — errors (output inside input, non-empty output, missing session) are shown in a message box.
3. The restoration checkbox state comes from `environment.restore_status()`: enabled when the `restore` extra is installed (the model may still need downloading — see section 6), disabled with a tooltip and a note line otherwise. The threshold is not shown; the engine default (7) is used.
4. Run is enabled only when both folders are set and a calibration exists. Starting it disables the tab controls and the Calibration tab, then `SortWorker` runs `pipeline.sort_session(...)`. One `SortEvent` per image drives the progress bar, the status label and the read-only log (`[i/N] name: score/10 -> good|bad[ -> restored/x.png]`, errors included; a damaged image is logged and never stops the run).
5. On success the summary line shows total/good/bad/restored/errors, the timestamped output folder is kept, and "Open output folder" opens it via `QDesktopServices.openUrl`. Failures are logged and shown in a message box.

## 5. Entry points and threading model

- `pcm-qar-gui` (gui-script) and `python -m pcm_qar.gui` both call `pcm_qar.gui.app:main`. `pcm-qar gui` (CLI subcommand) lazy-imports the same `main` and prints a friendly message (including the Linux `sudo apt install libxcb-cursor0` hint) if PySide6 or the Qt platform plugin cannot load.
- `main(argv)` accepts `--self-test`: build the window, show it, `processEvents()` once, exit 0. CI and the build check use it headlessly (`QT_QPA_PLATFORM=offscreen`).
- The `MainWindow` title is `PCM-QAR <version>` from the installed package metadata. Minimum size is about 900x600; native Qt style, no menus, no settings page, nothing but the two tabs.
- Threading: the GUI thread owns every widget. `QThread` workers (`CalibrateWorker`, `SortWorker`) run only engine calls and communicate exclusively by signals (`progress(int, int, str)`, `log(str)`, `done(object)`, `failed(str)`). Starting a worker disables the other tab (`busy_changed`); closing the window while a worker runs asks for confirmation and then waits for the thread to finish — no crash, no orphan thread.

## 6. Restoration (DeBCR) integration

Restoration availability is `environment.restore_status()` = `(extra_installed, reason)`, answered from package metadata and the weights folder without importing TensorFlow:

- extra not installed: checkbox disabled, reason explains the install (`pcm-qar[restore]`).
- extra installed, model present: enabled; the run restores directly.
- extra installed, model missing: enabled; when a run starts with the box ticked, `SortWorker` first calls `environment.ensure_restore_model(progress=...)` (status lines go to the log), which downloads and SHA-256-verifies the trained weights exactly like `pcm-qar setup`, then the sort proceeds.

The DeBCR model itself is loaded by the engine (`sort_session` -> restore runner), once per run, on the worker thread.

## 7. Behaviour details worth knowing

- **Where state is stored.** GUI calibration: `<user-data-dir>/pcm-qar/calibration/weights.json` plus `calibration_meta.json` (package version, date, image count — a sidecar; the engine's `weights.json` schema is unchanged). Per OS the base is Linux `~/.local/share/pcm-qar/` (platformdirs also honours `XDG_DATA_HOME`), macOS `~/Library/Application Support/pcm-qar/`, Windows `%LOCALAPPDATA%\pcm-qar\`; `PCM_QAR_HOME`, when set, is the pcm-qar folder itself (the engine's convention). The DeBCR weights live in the sibling `<home>/weights/` folder and are never touched or shadowed by calibration files. Nothing is written to the current directory by the app; a CLI `weights.json` in the working directory is a separate file the app does not read.
- **Button rules.** Calibrate: >= 9 rated, scores not all identical, nothing running. Assessment Run: both folders set, calibration present, nothing running. While a worker runs, its tab's controls and the other tab are disabled.
- **Output naming.** Assessment always writes to a new timestamped `<YYYY-MM-DD_HH-MM-SS>_sorted` folder inside the chosen output directory and validates it before starting, so a run can never overwrite earlier results (same guarantee as the CLI default).
- **Validation errors** (output inside input, non-empty output, missing folders) are engine `PcmQarError`s shown in a message box; button rules prevent the common cases but direct calls are still validated.
- **Version skew.** If the stored calibration was made by a different package version, the Assessment banner recommends recalibrating.
- **Known limits.** The GUI is tested on Linux and in CI on Linux and Windows; macOS is untested, and Windows has only CI (offscreen) coverage, no manual interactive run yet. Restoration needs the `restore` extra (about 2 GB with TensorFlow-CPU) and was not verified end to end for the 0.2.0 build (see section 11). Colour previews are shown through the engine's grayscale loader, so they appear in grayscale. Distribution is only `uv tool install` / `pipx install` (PyPI or a GitHub URL): no PyInstaller, no `.exe`, no macOS bundle; users launch `pcm-qar-gui` from a terminal.

## 8. Running the app and the tests

```bash
pip install -e ".[dev]"                       # or the README's uv/pipx installs
pcm-qar-gui                                   # desktop app
pcm-qar gui                                   # same, via the CLI
QT_QPA_PLATFORM=offscreen pcm-qar-gui --self-test   # headless window build check

QT_QPA_PLATFORM=offscreen pytest -q           # whole suite (GUI tests run offscreen)
QT_QPA_PLATFORM=offscreen pytest -q tests/gui # GUI tests only
```

GUI tests set the offscreen platform themselves (`tests/gui/conftest.py`) and redirect storage to `tmp_path`, so they never need a display and never write to the real user data folder. On Linux, if Qt reports the xcb plugin error, install `libxcb-cursor0` (see README).

## 9. How to change things

- **Add a feature:** put any new science in the engine first (`calibrate.py`/`sorting.py`/`environment.py`, re-exported from `pipeline.py`, with engine tests), then a worker method that calls it and reports by signal, then the smallest widget change. If a change seems to need maths in a tab or worker, it belongs in the engine instead.
- **Change button/banner behaviour:** the tab's `_update_controls`/`refresh_banner`/`refresh_restore` methods; cover it in `tests/gui/` first.
- **Change where calibration is stored:** `gui/storage.py` only (`_base_dir`, `calibration_dir`); keep `PCM_QAR_HOME` semantics and the `weights/` sibling untouched, and keep the meta write atomic.
- **Release:** bump the version in `pyproject.toml` and `src/pcm_qar/__init__.py`, run the full suite and `python -m build` + `twine check dist/*` locally, then tag `vX.Y.Z` and push the tag — the release workflow builds and publishes to PyPI by trusted publishing (OIDC, `environment: pypi`), with no API tokens in the repo. PyPI-side, the project must have a trusted publisher configured for this repository/workflow.

## 10. Performance

No separate GUI timings: the workers run the same engine calls as the CLI, so section 10 of coreengine_developer.md applies unchanged (600-image no-restore sort 39.67 s; DeBCR model load 12.64 s once per run; 24-patch demo restoration 10.28 s per image). The GUI adds only preview loads (one image at a time, percentile stretch) on the GUI thread and signal traffic, which is negligible next to feature extraction.

## 11. Decisions

One line per non-obvious decision, added during the build.

- Toolkit is PySide6 (not PyQt/Tkinter): permissive LGPL licensing for redistribution, strong `QThread`/signals and file dialogs; a core dependency so one `uv tool install`/`pipx install` gives the full app, but always imported lazily so the CLI works if Qt cannot load.
- Window is exactly a `QTabWidget` ("Calibration", "Assessment") with no menus or settings page, native Qt style — the app has exactly two operations.
- GUI calibration lives in the platformdirs user data folder (`calibration/` subfolder, `PCM_QAR_HOME` still honoured), never in the current directory, and never inside the DeBCR `weights/` folder; the sidecar `calibration_meta.json` carries version/date/count so the engine `weights.json` schema did not need new keys.
- `is_calibrated()` means the weights file exists; the meta sidecar only enriches the banner (a missing/corrupt meta shows "details unavailable" instead of pretending there is no calibration).
- Restoration availability is the engine's `restore_status()` boolean (extra installed); a missing model does not disable the checkbox — the worker downloads it first via `ensure_restore_model`, mirroring `pcm-qar setup`.
- Assessment writes to a freshly minted timestamped sub-folder (CLI naming) inside the chosen output directory and validates it before starting, which guarantees the engine's "empty folder" rule without asking the user to manage folder names.
- Previews load through the engine's `read_grayscale_float` (not the min-size-enforcing `load_image`) with a display-only 1/99-percentile stretch, so 16-bit and low-contrast images are visible while small previews still work; the stretch never touches scientific data.
- Restoration was not verified end to end for 0.2.0: the build machine had ~3 GB RAM under heavy swap, so the ~2 GB TensorFlow install and CPU inference were not attempted; the restore paths are covered by engine tests (skipped without the extra) and GUI tests with a monkeypatched `restore_status()`. Verify with a `restore` venv before relying on GUI restoration.
