# developer.md — pcm-qar code guide

This file describes how the code is organised. It must always match the repository (the tree below lists every file in the repository except caches and `.git/`; keep it in sync when you add or remove files).

## 1. What the program does

```
calibrate:  rated images + ratings.csv  ->  weights.json
sort:       session folder + weights.json + threshold  ->  good/  bad/  restored/  scores.csv
score:      one image + weights.json  ->  number in [0, 10]
setup:      download trained DeBCR weights  ->  <home>/weights/
check:      diagnose environment + self-tests  ->  OK/FAIL table
```

## 2. Stack and libraries

| Library | Where used | Why | Version |
|---|---|---|---|
| Python | everything | `pathlib`, `dataclasses`, `argparse`, `csv`, `json`, `tempfile`, `shutil` from the standard library | `>=3.9,<3.11` (tested on 3.9.25 and 3.10.22) |
| numpy | metrics, scoring, calibration, restore | all array maths, the fit is plain numpy | `==1.23.5` |
| Pillow | `loader.py`, `restore/` | reading and writing images (8/16-bit, RGB/gray) | `==11.3.0` |
| `debcr[tf-cpu]` (official DeBCR package, brings TensorFlow-CPU) | `restore/` only, optional extra `restore` | DeBCR restoration network | `==0.1.0` / TensorFlow-CPU `==2.11.0` |
| pytest | `tests/` only, optional extra `dev` | tests | `==8.4.2` |

Not used by pcm-qar code on purpose: SciPy, OpenCV, scikit-image, pandas, click. (SciPy and scikit-image can still be installed purely as transitive prerequisites of `debcr` when the `restore` extra is used; pcm-qar itself never imports them.) The metrics use their own small convolution and filter code (`metrics/mathutils.py`), the CLI uses `argparse`, the CSV files are read with `csv`. Keep the base install at numpy + Pillow.

The direct versions are pinned exactly (`==`) in `pyproject.toml`; `debcr[tf-cpu]==0.1.0` in turn exact-pins `tensorflow-cpu==2.11.0` and `numpy==1.23.5`, while its other transitive prerequisites (for example matplotlib and scikit-image) are left to pip's resolver. DeBCR is neither a submodule nor copied into the repo: it is the pinned PyPI package `debcr[tf-cpu]` (extra `restore`). Only the trained model weights are downloaded, by `pcm-qar setup`, into the user data folder `<home>` (`PCM_QAR_HOME`, else Linux `~/.local/share/pcm-qar`, macOS `~/Library/Application Support/pcm-qar`, Windows `%LOCALAPPDATA%\pcm-qar`). A normal `pip install ".[restore]"` therefore works from any clone. TensorFlow 2.11 limits the supported Python versions (see `requires-python`). To update DeBCR: change the pin and, if needed, the weights URL and hash in `config.py`, re-verify section 6, run the full tests.

## 3. Repository tree and purpose of each file

```
pcm-qar/
├── pyproject.toml            package metadata, license (MIT), pinned dependencies, extras (restore, dev), console script `pcm-qar`, pytest marker `slow`
├── LICENSE                   MIT license text
├── README.md                 user guide (install, calibrate, sort, troubleshooting)
├── developer.md              this file
├── .gitignore                ignores caches, egg-info, venvs, weights.json, *_sorted/
├── examples/
│   └── demo/
│       ├── images/           10 demo phase-contrast images (1.bmp ... 10.bmp), used for the quick start
│       └── ratings.csv       the author's ratings of the demo images
├── src/pcm_qar/
│   ├── __init__.py           package version `__version__`
│   ├── __main__.py           lets `python -m pcm_qar` run the CLI
│   ├── cli.py                argparse definitions of all commands, turns exceptions into one-line messages and exit codes
│   ├── config.py             constants only: metric names and order, directions (H/L), analysis constants, defaults (threshold 7, ridge lambda, minimum images, patch size 128, image extensions), DeBCR weights pin (`DEBCR_WEIGHTS_URL`, `DEBCR_WEIGHTS_SHA256`)
│   ├── loader.py             `load_image` (any supported image -> 2D float array in [0,1]) and `crop_border`
│   ├── features.py           `extract_features(path)` -> the 9 raw metric values in fixed order; cleans NaN/inf; raises `ImageReadError`
│   ├── scoring.py            `normalise` (min-max, direction flip, clip) and `score = 10 * w.f`
│   ├── weights.py            `Calibration` dataclass; `save`/`load` of weights.json with strict validation
│   ├── calibrate.py          reads ratings CSV, matches images by file name, fits weights (projected gradient on the simplex), writes weights.json
│   ├── sorting.py            `run_sort`: scan folder, score, copy to good/bad, call restoration, write scores.csv
│   ├── environment.py        `setup` (download and verify the trained DeBCR weights) and `check` (diagnostic table and self-test)
│   ├── metrics/
│   │   ├── __init__.py       exports `compute_all_*` functions
│   │   ├── sharpness.py      Laplacian variance, spectral energy fraction, spectral slope, edge width
│   │   ├── noise.py          noise sigma (Immerkaer and flat-region estimate) and SNR in dB
│   │   ├── exposure.py       clipping fraction, dynamic range, RMS contrast, mean brightness
│   │   └── mathutils.py      convolution, Gaussian blur, kernels, rank correlation (small helpers, numpy only)
│   └── restore/
│       ├── __init__.py       public function `restore_image(path, out_path)`
│       ├── prepare.py        reflection-pad to a multiple of 128, build the DeBCR input, return original shape and tile grid
│       ├── runner.py         runs DeBCR in-process through the `debcr` Python API (lazy import, model loaded once per run, CPU), finds the weights
│       └── postprocess.py    stitches tiles, crops to original size, saves PNG
└── tests/
    ├── conftest.py           fixtures: synthetic images, temp sessions
    ├── test_loader.py        formats, bit depths, colour conversion
    ├── test_features.py      9 finite values, fixed order
    ├── test_scoring.py       normalisation, direction flip, clipping, score range
    ├── test_calibrate.py     any N, name matching, error cases, weight constraints, weight recovery
    ├── test_sort.py          threshold edge, clashes, corrupt files, empty folder, originals untouched
    └── test_restore.py       pad/stitch round trip; real DeBCR run (marked `slow`)
```

## 4. Scoring method (poster method)

For image j and metric i, with raw value `x_ij`:

```
f_ij = (x_ij - min_i) / (max_i - min_i)        min/max over the calibration images
f_ij = 1 - f_ij                                if the metric is "lower is better" (edge_width, clipping_fraction)
f_ij = clip(f_ij, 0, 1)                        (matters for new images outside the calibration range)
Q_j  = rating_max * sum_i w_i f_ij  =  rating_max * (w . f_j)  w_i >= 0, sum_i w_i = 1   =>   Q in [0, rating_max]   (rating_max = 10.0 by default)
```

Vector view: `f_j` is a point in the unit cube of 9 dimensions, `w` is a direction on the simplex, and `Q` is 10 times the projection of `f_j` onto `w`.

Metric order (fixed everywhere): `laplacian_variance, spectral_energy, spectral_slope, edge_width, snr_db, clipping_fraction, dynamic_range, mean_brightness, rms_contrast`.

Directions follow the poster: all "higher is better" except `edge_width` and `clipping_fraction`. They are in `config.DIRECTIONS` and stored in `weights.json`, so a calibration file is self-contained.

Constant metric (`max == min` on the calibration set): its `f` is set to 0.5 for every image and the calibration prints a warning.

### Fitting

With `F` an N x 9 matrix of normalised features and `r` the ratings:

```
minimise  (1/N) * || 10 F w - r ||^2  +  lambda * || w - w0 ||^2,     w0 = (1/9, ..., 1/9)
subject to  w >= 0,  sum(w) = 1
```

The problem is a convex quadratic. It is solved by projected gradient descent with step `1/L` (L = largest eigenvalue of the Hessian), projecting onto the simplex after each step (sort-based projection, `calibrate.project_simplex`), for at most 10000 iterations (`calibrate.PGD_MAX_ITER`) and stopping early when `||w_new - w|| < 1e-12` (`calibrate.PGD_TOL`). `lambda = config.RIDGE_LAMBDA` (0.01). No SciPy.

Constraints on the input: at least 9 usable images (recommended 10 or more), ratings inside `[0, 10]`, not all ratings identical. A warning is printed if the rating spread is below 3 points.

### weights.json schema (version 1)

```json
{
  "schema_version": 1,
  "package_version": "0.1.0",
  "metric_names": ["laplacian_variance", "...", "rms_contrast"],
  "weights": [0.1, "... 9 numbers, >= 0, sum 1"],
  "mins": ["... 9 numbers"],
  "maxs": ["... 9 numbers"],
  "directions": ["H", "H", "H", "L", "H", "L", "H", "H", "H"],
  "n_images": 10,
  "rating_max": 10.0,
  "ridge_lambda": 0.01,
  "train_rmse": 0.0,
  "train_mae": 0.0,
  "train_spearman": 0.0
}
```

`load` rejects files with a different schema version, missing fields, wrong metric names or lengths, negative or non-finite weights, weights that do not sum to 1 (tolerance 1e-6), non-finite or inverted (`min > max`) ranges, and directions other than `H`/`L`. A constant metric (`min == max`) is allowed and scores as 0.5 (see above).

## 5. Command-line interface

| Command | Arguments | Notes |
|---|---|---|
| `pcm-qar calibrate IMAGES_DIR RATINGS_CSV` | `--out weights.json` | CSV columns `image,rating`; extra columns ignored |
| `pcm-qar score IMAGE` | `--weights weights.json` | prints `Image: <name>  Quality Score: x.xx/10` |
| `pcm-qar sort SESSION_DIR` | `--threshold 7` `--weights weights.json` `--out DIR` `--no-restore` | default out dir: a new folder `<YYYY-MM-DD_HH-MM-SS>_sorted` next to the session folder; score >= threshold goes to good |
| `pcm-qar setup` | `--home DIR` | downloads the trained DeBCR weights into `<home>/weights/` |
| `pcm-qar check` | `--home DIR` | diagnostic table and self-test; restore parts show `SKIPPED` (not failed) when TensorFlow/debcr are not installed |
| any | `--version` `--help` | |

Exit codes: 0 success (for `check`: every required part OK, with absent restore parts shown as `SKIPPED`), 2 expected user error or failed `check` (message printed, no traceback), 1 unexpected error.

`scores.csv` columns: `image,score,destination,restored_file,status` where status is `ok`, `error: <reason>` or `restore-failed: <reason>`.

## 6. DeBCR integration

DeBCR is the official package https://github.com/DeBCR/DeBCR (PyPI `debcr`, MIT license). It is a pinned dependency of the `restore` extra (`debcr[tf-cpu]`) and is called in-process through its Python API. All values below were verified empirically on the build machine.

- Pinned version: `debcr[tf-cpu]==0.1.0` (brings `tensorflow-cpu==2.11.0`)
- Python and numpy versions that work: Python `>=3.9,<3.11` (tested on Python 3.9.25 and 3.10.22) with `numpy==1.23.5` (TensorFlow 2.11 does not support Python 3.11+)
- API used to load the model and predict: `debcr.model.init(weights_dir, input_size=128)` to load the checkpoint once, then `debcr.model.predict(model, patches, batch_size=32)` for inference (note: `debcr.model.predict` squeezes 1-patch inputs to 2D `(128, 128)`, so `runner.py` normalizes 2D output back to `(1, 128, 128)`). TensorFlow logs are silenced with `TF_CPP_MIN_LOG_LEVEL=3` (set via `os.environ.setdefault` before import) and `logging.getLogger("tensorflow").setLevel(logging.ERROR)` plus the same for the `absl` logger; stdout is also redirected around model load and prediction in `runner.py`.
- Input expected (format, dtype, value range, shape, patch size): `np.ndarray` of `float32`, values in `[0.0, 1.0]`, shape `(N, 128, 128)` (non-overlapping `128x128` patches extracted in row-major `(row, col)` order from a reflection-padded 2D grayscale image; `debcr.data.crop`/`stitch` is not used because it uses 0.5 overlap blending and has an indexing bug on non-square grids)
- Output (shape, dtype, value range): `np.ndarray` of `float32`, shape `(N, 128, 128)` (or `(128, 128)` when `N == 1`, reshaped to `(1, 128, 128)`), unbounded float values near `[0.0, 1.0]` (can slightly overshoot `[0, 1]`)
- Trained weights (source URL, file, size, sha256, why this model): `https://zenodo.org/api/records/15575890/files/LM_CARE_S.mediterranea_DeBCR.zip/content` (Zenodo `10.5281/zenodo.12626121`), file `LM_CARE_S.mediterranea_DeBCR.zip`, size `894076` bytes, sha256 `22ad85546a8b35d549fbce1e7c2cae65ebd684ba65d358fcefdfea3587351c78`; chosen because it is the 2D low-to-high-SNR denoising model (`LM_CARE_S.mediterranea_DeBCR`) rather than a fluorescence deconvolution/super-resolution model (STED/SIM), making it suitable for 2D phase-contrast denoising
- CPU-only run (`CUDA_VISIBLE_DEVICES=""`; the `tf-cpu` build uses no GPU) and time: verified on CPU — model load 12.64s (once per `sort` run) and restoration of a 480x752 demo image (24 patches of 128x128) in 10.28s (see Performance)
- Tile order used by stitching: row-major (`for r in range(rows): for c in range(cols): idx = r * cols + c`), non-overlapping `128x128` patches
- Output conversion rule to image file: clip to `[0.0, 1.0]`, then scale linearly to `uint8` (`round(x * 255)`) — or to `uint16` (`round(x * 65535)`) when the input bit depth is 16 — and save as PNG without contrast stretching

Rules of the integration:

- The network output is kept as it is. Only stitching, cropping to the original size and file conversion are done.
- Images are never resized. They are padded by reflection to a multiple of 128 and cropped back.
- `debcr` and TensorFlow are imported lazily, so scoring, calibration and `sort --no-restore` work without the `restore` extra.
- The model is loaded once per `sort` run and reused for every image.
- Weights are looked up in env var `PCM_QAR_WEIGHTS_DIR`, else `<home>/weights/` (`<home>` itself comes from `--home`, else `PCM_QAR_HOME`, else the platform user-data folder). They are not stored in this repository.
- No absolute path from a developer machine is stored anywhere. Restoration runs in-process on in-memory arrays and writes no intermediate files; the only temporary directories are in `environment.py` (the weights download in `setup` and the self-tests in `check`) and are removed on exit, also on failure.

## 7. Behaviour details worth knowing

- `sort` copies files (originals untouched), keeps file names, adds a numeric suffix on a name clash, scans the session folder non-recursively, ignores hidden and non-image files.
- A failing image is recorded in `scores.csv` and the run continues. A failing restoration leaves the image in `bad/`.
- Restoration is checked before the loop starts: if TensorFlow or the weights are missing, `sort` exits with code 2 and tells the user to install, run `setup`, or use `--no-restore`.
- Every `sort` run writes a new folder `<YYYY-MM-DD_HH-MM-SS>_sorted` next to the session folder (suffix `_2`, `_3` on a clash). Earlier results are never overwritten. `--out` refuses an existing non-empty folder.
- The output folder must not be inside the session folder.

## 8. Running the tests

```bash
pip install -e ".[restore,dev]"
pytest -q tests                      # everything
pytest -q tests -m "not slow"        # without the DeBCR run
```

Tests create all synthetic data in `tmp_path`; they never write into the repository.

## 9. How to change things

- **Add or remove a metric:** implement it in `metrics/`, add the name to `config.METRIC_NAMES` and `DIRECTIONS`, return it from `features.py`, bump `schema_version` in `weights.py`, update tests and the schema above.
- **Change a direction (for example mean brightness):** edit `config.DIRECTIONS`, then calibrate again. Old `weights.json` files keep their own stored directions.
- **Update DeBCR:** change the pinned `debcr` version in `pyproject.toml` (and the weights URL and hash in `config.py` if they changed), re-verify section 6, run the slow tests.
- **Change the default threshold or ridge strength:** `config.py`, then update README and this file.

## 10. Performance

Measured on CPU (Python 3.9.25, `numpy==1.23.5`, `tensorflow-cpu==2.11.0`, `CUDA_VISIBLE_DEVICES=""`):

- 600-image `sort --no-restore` (128x128 PNGs): 39.67 s (66.1 ms/image)
- Single 4000x4000 PNG feature extraction: 35.46 s
- DeBCR CPU model load (once per `sort` run): 12.64 s
- DeBCR CPU restoration of a 480x752 demo image (24 patches of 128x128): 10.28 s

## 11. Decisions

One line per non-obvious decision, added during the build.

- `requires-python = ">=3.9,<3.11"` because `debcr[tf-cpu]==0.1.0` depends on `tensorflow-cpu==2.11.0`, which only supports Python up to 3.10.
- Custom non-overlapping `128x128` row-major tiling in `restore/prepare.py` and `restore/postprocess.py` instead of `debcr.data.crop`/`stitch`, because `debcr`'s built-in helpers apply 0.5-overlap cosine blending (disallowed by our no-blending rule) and have a `nx != ny` indexing bug.
- `features.py`: `extract_features(path)` -> the 9 raw metric values in fixed order; replaces `NaN` with `0.0` and `+/-inf` with `+/-1e6`; raises `ImageReadError` on unreadable or undersized images.
- Keep the `restore` extra as the single pin `debcr[tf-cpu]==0.1.0`: its metadata exact-pins `tensorflow-cpu==2.11.0` and `numpy==1.23.5`, verified in fresh installs on Python 3.9.25 and 3.10.22 (`pip install -e ".[restore,dev]"`, `setup`, `check`, full tests) and in a non-editable install from a deleted copy (`setup`, `check`, `calibrate`, `sort` from another directory).
- Removed the stray `files/` folder (stale duplicate copies of `README.md`, `developer.md` and the deleted build-plan file from an intermediate commit): the tree in section 3 lists every repository file, and duplicates would have contradicted it.
- Section 6 CPU timing uses the measured values in section 10 (model load 12.64s; 480x752 restoration 10.28s) rather than earlier preliminary estimates, so both sections agree.
