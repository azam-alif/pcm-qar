# pcm-qar

**Phase-contrast microscopy quality assessment and restoration.**

After an imaging session you may have 500–600 images. Checking them one by one is slow. `pcm-qar` does it for you:

1. You rate about 10 of your own images (a number from 0 to 10) in a CSV file.
2. `pcm-qar` learns what *you* call a good image (this is called **calibration**).
3. For every new session, it scores each image from 0 to 10 and sorts the images into folders:

| Folder | What goes in |
|---|---|
| `good/` | images with score **at or above** your threshold (for example 7) |
| `bad/` | images with score **below** your threshold |
| `restored/` | the `bad/` images after restoration with the DeBCR neural network |

Your original images are never changed or moved. They are only copied.

---

## 1. What you need

- Python 3.9 or 3.10 (`>=3.9,<3.11`; tested on Python 3.9.25 and 3.10.22)
- Git
- An internet connection for the first setup (the DeBCR model is downloaded once)
- About 2 GB of free disk space if you want the restoration step (mostly TensorFlow; the DeBCR weights themselves are under 2 MB)
- No GPU is needed: the `restore` extra installs the TensorFlow-CPU build, and restoration runs on the CPU

Windows and Linux are supported (engine: tested on Linux; desktop app: CI on Linux and Windows; macOS not tested).

## 2. Install

```bash
git clone https://github.com/azam-alif/pcm-qar
cd pcm-qar

python -m venv .venv                 # optional but recommended
source .venv/bin/activate            # Windows: .venv\Scripts\activate

pip install ".[restore]"             # scoring + restoration
pcm-qar setup                        # downloads the trained DeBCR model (once)
pcm-qar check                        # confirms that everything works
```

You can also install straight from GitHub without cloning:

```bash
pip install "pcm-qar[restore] @ git+https://github.com/azam-alif/pcm-qar"
pcm-qar setup
```

If you only want scoring and sorting, without restoration, install with `pip install .` and add `--no-restore` when you sort.

### Desktop app (recommended install)

The easiest way to install everything, including the desktop app, is with [uv](https://docs.astral.sh/uv/) (on Windows: `winget install astral-sh.uv`; uv downloads Python 3.10 itself):

```bash
uv tool install --python 3.10 "pcm-qar[restore]"
```

[pipx](https://pipx.pypa.io/) does the same thing:

```bash
pipx install --python python3.10 "pcm-qar[restore]"
```

(Until the package is live on PyPI, use `"pcm-qar[restore] @ git+https://github.com/azam-alif/pcm-qar"` instead of `"pcm-qar[restore]"` in either command.)

Start the app from any terminal with:

```bash
pcm-qar-gui        # or: pcm-qar gui
```

If the command is not found in a new terminal, run `uv tool update-shell` (or `pipx ensurepath`) once and open a new terminal. Update with `uv tool upgrade pcm-qar` (or `pipx upgrade pcm-qar`); remove with `uv tool uninstall pcm-qar` (or `pipx uninstall pcm-qar`). On Linux, if Qt reports the xcb plugin error, install the cursor library: `sudo apt install libxcb-cursor0`. On Windows, the Microsoft Visual C++ Redistributable may be required by TensorFlow. First run: `pcm-qar setup` downloads the DeBCR model once — or simply tick restoration in the app, which downloads it on the first restored run.

The app has two tabs. **Calibration**: open images, give each a score from 0 to 10 (at least 9 images, using the whole range), and calibrate — this saves the app's own calibration in your user data folder (Linux: `~/.local/share/pcm-qar/calibration/`, Windows: `%LOCALAPPDATA%\pcm-qar\calibration\`, macOS: `~/Library/Application Support/pcm-qar/calibration/`), separate from any CLI `weights.json` in your working folder (the app does not read that file). **Assessment**: choose an input session folder and an output folder, optionally tick "Restore bad images (DeBCR)", and press Run; results go to a new timestamped sub-folder such as `2026-12-13_14-30-00_sorted/` inside your output folder, with the same `good/`/`bad/`/`restored/`/`scores.csv` layout as the CLI.

`pcm-qar check` prints OK, FAIL or SKIPPED for each part (restore parts are SKIPPED when the `restore` extra is not installed) and tells you how to fix every FAIL.

`pcm-qar setup` downloads the trained DeBCR model weights (`LM_CARE_S.mediterranea_DeBCR.zip`, 894,076 bytes) from Zenodo, verifies their SHA-256 checksum, and stores them in your user data folder (Linux: `~/.local/share/pcm-qar/weights/`; macOS: `~/Library/Application Support/pcm-qar/weights/`; Windows: `%LOCALAPPDATA%\pcm-qar\weights\`) — never in this repository checkout. You only need it once; running `setup` again is safe and will not re-download a verified copy.

## 3. Quick start with the demo images

The repository includes 10 demo images with ratings, so you can try everything at once.

```bash
pcm-qar calibrate examples/demo/images examples/demo/ratings.csv
```

Example output:

```
Warning: Metric 'clipping_fraction' is constant across calibration images (min == max); its normalised value is fixed to 0.5.
Calibrated on 10 images (skipped: 0)
Weights:
  laplacian_variance     0.0515
  spectral_energy        0.0000
  spectral_slope         0.2227
  edge_width             0.6036
  snr_db                 0.1222
  clipping_fraction      0.0000
  dynamic_range          0.0000
  mean_brightness        0.0000
  rms_contrast           0.0000
Train RMSE: 0.7232  MAE: 0.6801  Spearman: +0.7916
Saved weights to: weights.json
```

This creates `weights.json`. Now score one image:

```bash
pcm-qar score examples/demo/images/1.bmp
```

Scores of the demo images after this calibration:

| Image | Your rating | Score (0–10) |
|---|---|---|
| 1.bmp | 6 | 6.67 |
| 2.bmp | 4 | 3.51 |
| 3.bmp | 4 | 4.78 |
| 4.bmp | 6 | 5.58 |
| 5.bmp | 5 | 5.29 |
| 6.bmp | 7 | 6.55 |
| 7.bmp | 8 | 7.12 |
| 8.bmp | 5 | 5.76 |
| 9.bmp | 6 | 4.97 |
| 10.bmp | 4 | 5.02 |

## 4. Use it on your own data

### Step A — Rate your images (once)

Pick **10 or more** images from your own microscope. Put them in one folder, for example `my_rated_images/`.

Create a CSV file, for example `my_ratings.csv`, with two columns named `image` and `rating`:

```csv
image,rating
img_001.tif,9
img_002.tif,2
img_003.tif,6
```

- `image` is the file name inside the folder.
- `rating` is your own score from 0 (worst) to 10 (best).
- **Use the whole range.** Include some very bad images (1–3), some middle images and some excellent ones (9–10). The program learns by comparing your images, so if all your ratings are between 5 and 6 it has little to learn from.
- 10 images is enough. More (for example 30 or 100) is allowed and makes the result more reliable. File names can be anything, and the folder may contain extra images that are not in the CSV (they are ignored).
- At least 9 rated images are required.

### Step B — Calibrate (once per microscope setup)

```bash
pcm-qar calibrate my_rated_images/ my_ratings.csv
```

This writes `weights.json` in the current folder. Use `--out other_name.json` to save it somewhere else.

Calibrate again if you change the microscope, the objective, the specimen type or the camera settings, because the meaning of "good" can change with them.

### Step C — Sort a new session

```bash
pcm-qar sort my_session/ --threshold 7
```

Example output:

```
[1/10] 1.bmp: 6.67/10 -> bad -> restored/1.png
[2/10] 10.bmp: 5.02/10 -> bad -> restored/10.png
[3/10] 2.bmp: 3.51/10 -> bad -> restored/2.png
[4/10] 3.bmp: 4.78/10 -> bad -> restored/3.png
[5/10] 4.bmp: 5.58/10 -> bad -> restored/4.png
[6/10] 5.bmp: 5.29/10 -> bad -> restored/5.png
[7/10] 6.bmp: 6.55/10 -> bad -> restored/6.png
[8/10] 7.bmp: 7.12/10 -> good
[9/10] 8.bmp: 5.76/10 -> bad -> restored/8.png
[10/10] 9.bmp: 4.97/10 -> bad -> restored/9.png
Summary: total=10, good=1, bad=9, restored=9, errors=0. Output: 2026-12-12_18-07-09_sorted
```

The results appear in a new folder next to your session folder. Its name is the date and time of the run, for example `2026-12-12_18-07-09_sorted/`. Every run makes a new folder, so earlier results are never overwritten:

```
2026-12-12_18-07-09_sorted/
  good/        images with score >= 7
  bad/         images with score < 7
  restored/    restored version of every image in bad/ (PNG, named `<stem>.png`)
  scores.csv   every image, its score, where it went, and any problem
```

Options:

| Option | Meaning |
|---|---|
| `--threshold 7` | your cut-off score; default is 7 |
| `--weights path/to/weights.json` | use a different calibration file (default: `weights.json` in the current folder) |
| `--out folder` | choose the output folder yourself (it must not already contain files, and must not be inside the session folder) |
| `--no-restore` | only sort into `good/` and `bad/`; skip DeBCR |

One damaged or unreadable image never stops the run. It is listed in `scores.csv` with the reason, and all other images are still processed.

### Other commands

| Command | What it does |
|---|---|
| `pcm-qar score IMAGE` | prints the score of a single image |
| `pcm-qar gui` | launches the desktop app (same as `pcm-qar-gui`) |
| `pcm-qar check` | checks the installation |
| `pcm-qar setup` | downloads the restoration model weights |
| `pcm-qar --help` | lists everything |

## 5. How the score works (short version)

For every image, 9 physical measurements are made:

- **Sharpness:** Laplacian variance, spectral energy, spectral slope, edge width
- **Noise:** signal-to-noise ratio
- **Exposure and contrast:** clipping fraction, dynamic range, mean brightness, RMS contrast

Each measurement is scaled between 0 and 1 using the lowest and highest values seen in your rated images (so that "0" is the worst of your images and "1" is the best). The 9 numbers are then combined with weights, and the weights are the part learned from your ratings:

```
Q = 10 × (w1·f1 + w2·f2 + ... + w9·f9)
```

If you picture the 9 scaled measurements as a 9-dimensional vector **f** and the weights as a vector **w**, the score is simply `10 × (w · f)`. The weights are never negative and add up to 1, so the score always stays between 0 and 10.

Because the scaling comes from your rated images, the score tells you "how close is this image to the best and worst of *my* examples". A score is therefore comparable only with images made under similar conditions.

The restoration uses **DeBCR** (a physics-informed neural network). It works on 128 × 128 pixel tiles, so faint tile edges can sometimes be visible in `restored/`. The program keeps the network output exactly as it is.

## 6. Troubleshooting

| Message or problem | What to do |
|---|---|
| `usable rated images found; at least 9 are required` | add more rated images to the CSV |
| `All ratings are identical` | rate a wider range of images |
| `Weights file not found` | run `pcm-qar calibrate` first, or pass `--weights` |
| `DeBCR restoration requires the \`restore\` extra` | `pip install ".[restore]"`, or use `--no-restore` |
| `DeBCR weights not found` | run `pcm-qar setup` |
| `pcm-qar setup` cannot download | check your internet connection and run it again; it is safe to repeat |
| An image shows `error` in `scores.csv` | the file is damaged or in an unsupported format; supported: bmp, png, tif/tiff, jpg/jpeg, 8-bit and 16-bit, grayscale or colour |
| `pcm-qar: command not found` | activate your virtual environment, or use `python -m pcm_qar` |
| `pcm-qar-gui: command not found` after a uv/pipx install | run `uv tool update-shell` (or `pipx ensurepath`) once and open a new terminal |
| Qt xcb plugin error when starting the app (Linux) | `sudo apt install libxcb-cursor0`, then start the app again |
| Almost everything lands in `bad/` | your threshold may be too high for your own ratings; check `scores.csv` and your rated images, or lower `--threshold` |

If something still fails, run `pcm-qar check` and read its output first.

## 7. For developers

See [coreengine_developer.md](coreengine_developer.md) for the engine code structure, libraries, file-by-file description and how to run the tests, and [app_developer.md](app_developer.md) for the desktop app.

## 8. Credits

- Poster and method: A. Azam, M. A. S. Mahodi, M. E. Hoque, Department of Physics, Shahjalal University of Science and Technology, Sylhet, Bangladesh.
- Restoration network: DeBCR, R. Li et al., *Communications Engineering* 5(1), 25 (2026), installed as the `debcr` Python package (https://github.com/DeBCR/DeBCR, MIT license); its trained model is downloaded by `pcm-qar setup`. Please cite it if you use the restoration results.

## AI Assistance

This project was developed with AI-assisted coding using **Muse Ember 1.1** as the language model through the **OpenCode** coding agent.

AI assistance was used for code generation, implementation, debugging, and software development. The project conception, research methodology, system requirements, and development direction were led by the author.

The author is responsible for the project's scientific methodology, code review, testing, and final implementation.

## 9. License

MIT License, see the file [LICENSE](LICENSE). You are free to use, copy, modify and share this software.
