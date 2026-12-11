# cine_diffusion

MCVD ([voletiv/mcvd-pytorch](https://github.com/voletiv/mcvd-pytorch)) applied to cine MRI.

This project builds on **MCVD: Masked Conditional Video Diffusion** by Vikram
Voleti, Alexia Jolicoeur-Martineau and Christopher Pal (NeurIPS 2022). The MCVD
code is not included in this repository; `scripts/setup_mcvd.sh` fetches it from
the original repository at a pinned commit. See [Acknowledgements](#acknowledgements) and [License](#license).

## Project structure

The upstream MCVD checkout at `src/mcvd-pytorch/` is a **pristine clone** and is
gitignored. Everything CineMRI-specific lives in this repo:

```
.
├── configs/
│   └── cinemri224_big.yml          # MCVD config for 224×224 cine MRI (passed as --config)
├── patches/                        # changes to MCVD that cannot be injected from outside,
│   ├── 0001-best-checkpoint.patch  #   applied to the clone by scripts/setup_mcvd.sh
│   └── 0002-scipy-interval-kwarg.patch
├── scripts/
│   ├── setup_mcvd.sh               # clone MCVD at the pinned commit and apply patches/
│   ├── train_cinemri.sh            # example training run (settings via environment variables)
│   ├── predict_cinemri.sh          # example inference run (settings via environment variables)
│   ├── time_inference_cinemri.py   # benchmark sampling time for one case
│   └── plot_h5_frame.py            # save a frame from patches.h5 / predictions.h5 as PNG
├── src/
│   ├── cine_diffusion/
│   │   ├── data/
│   │   │   └── cinemri.py          # CineMRIDataset: reads patches.h5 + *_cases.csv
│   │   ├── mcvd_patch.py           # registers `dataset: CINEMRI` in MCVD at runtime
│   │   └── inference.py            # sampler (DDPM/DDIM) and precision (fp32/bf16/fp16) options
│   └── mcvd-pytorch/               # MCVD clone (created by setup_mcvd.sh, gitignored)
├── utils/                          # data preparation, see "Data" below
│   ├── download/
│   │   ├── trackrad2025_download.py  # 1. download TrackRAD2025 from Hugging Face
│   │   └── ucf101_download.sh        #    (UCF101, for experiments on natural video)
│   ├── get_file_paths.py           # 2. index all sequences -> data/file_path.csv
│   ├── split_data/
│   │   └── split_trackrad.py       # 3. patient-level train/val/test split
│   └── patches/
│       ├── patch_generator.py      # 4. resample + normalize sequences -> patches.h5
│       └── ucf101_convert.py       #    (UCF101 -> MCVD's HDF5 format, grayscale)
├── train_cinemri.py                # training launcher: sets up MCVD, then runs its main.py
├── predict_cinemri.py              # inference over a whole split -> predictions.h5
├── demo_cinemri.py                 # predict and plot a single sequence
├── data/                           # split CSVs etc. written by utils/ (gitignored)
├── experiments/                    # checkpoints and logs (gitignored)
├── pyproject.toml / uv.lock        # dependencies (uv)
└── LICENSE                         # Apache-2.0
```

## Setup

```bash
uv sync
./scripts/setup_mcvd.sh     # clone MCVD at the pinned commit + apply patches/
```

`scripts/setup_mcvd.sh` is idempotent; re-run it after changing anything in `patches/`.

## Training

Prepare the data first (see [Data](#data)). Then either use the example run
script, which takes its settings from environment variables:

```bash
DATA_PATH=<dir with patches.h5> CASE_DIR=data/labels/TrackRAD/thorax_only \
EXP=experiments/my_run ./scripts/train_cinemri.sh
```

or call the launcher directly with any MCVD `main.py` arguments:

```bash
./train_cinemri.py --config configs/cinemri224_big.yml --data_path <dir with patches.h5> \
    --exp experiments/my_run --ni --config_mod "data.case_dir=data/labels/TrackRAD/thorax_only"
```

`DATA_PATH` is required; all other settings in `scripts/train_cinemri.sh`
(`GPU`, `SEED`, `NUM_WORKERS`, `RESUME_TRAINING`, ...) have defaults and can be
overridden the same way.

## Inference

Predict every case of a split and write `predictions.h5` (conditioning frames,
ground truth and prediction per case):

```bash
CKPT=experiments/my_run/logs/best_checkpoint.pt DATA_PATH=<dir with patches.h5> \
CASE_DIR=data/labels/TrackRAD/thorax_only OUTPUT_DIR=experiments/my_run/predictions \
SPLIT=test ./scripts/predict_cinemri.sh
```

`SAMPLER=ddim`, `SUBSAMPLE` (number of sampling steps), `PRECISION=bf16` and
`BATCH_SIZE` trade quality for speed; see the top of the script for all options,
or call `./predict_cinemri.py --help` directly.

To try a checkpoint on a single sequence and look at the result:

```bash
./demo_cinemri.py --ckpt_path experiments/my_run/logs/best_checkpoint.pt \
    --data_path <dir with patches.h5> --case_dir data/labels/TrackRAD/thorax_only \
    --output_dir demo_output
```

This writes `demo_frames.png` (conditioning frames, ground truth and prediction)
and `demo_motion.png` (last minus first frame, for prediction and ground truth).

## Why it is split this way

Four things needed to change inside MCVD; two of them can be injected from
outside, the other two are small patch files:

* **The dataset registry.** `datasets/__init__.py` gates on a module-level
  `DATASETS` list and an if/elif chain in `get_dataset()`. `mcvd_patch.py`
  appends to the list in place and wraps the function. This must happen before
  `runners` is imported, because `runners/ncsn_runner.py` does
  `from datasets import get_dataset`, which binds the name at import time —
  `train_cinemri.py` enforces that ordering.
* **The CUDA host compiler.** The JIT build of `models/better/op` needs
  `-ccbin g++-10`; the launcher sets `NVCC_PREPEND_FLAGS` instead of editing
  `upfirdn2d.py`.
* **Best-checkpoint saving.** This one sits mid-loop in `NCSNRunner.train()` and
  cannot be monkeypatched at a sensible granularity, so it stays a patch file
  (`patches/0001-best-checkpoint.patch`).
* **scipy compatibility.** The metric code calls `st.norm.interval(alpha=...)`,
  a keyword that scipy removed in 1.11; passing the value positionally works on
  old and new versions (`patches/0002-scipy-interval-kwarg.patch`).

## Data

The model is trained on the 2D sagittal cine-MRI sequences of the
[TrackRAD2025](https://trackrad2025.grand-challenge.org/trackrad2025/) challenge
([dataset](https://huggingface.co/datasets/LMUK-RADONC-PHYS-RES/TrackRAD2025),
CC-BY-NC-4.0, [paper](https://arxiv.org/abs/2503.19119)). No image data is
included in this repository; prepare it with the four steps below, run from the
repository root.

**1. Download** the dataset from the Hugging Face Hub (needs `huggingface_hub`).
The unlabeled training data used here is large; `--allow-patterns` restricts the
download to part of it.

```bash
python utils/download/trackrad2025_download.py --local-dir /path/to/TrackRAD2025 \
    --allow-patterns "trackrad2025_unlabeled_training_data/*"
```

**2. Index** all sequences into one CSV (identifier, case, image path, frame
rate, scanned region, number of frames, size and spacing). Only the `.mha`
headers are read, so this takes a few minutes.

```bash
python utils/get_file_paths.py \
    --data-dir /path/to/TrackRAD2025/trackrad2025_unlabeled_training_data \
    --out data/file_path.csv
```

**3. Split** the patients into train/val/test (needs `scikit-learn`). Only
thorax patients go into validation and test (15 patients each); the split is
stratified by acquisition center and sequence duration, with a fixed seed.
`--mode thorax` keeps thorax patients only, `--mode all` adds every non-thorax
patient to the training set.

```bash
python utils/split_data/split_trackrad.py --mode thorax \
    --file-paths data/file_path.csv --out-dir data/labels/TrackRAD/thorax_only
python utils/split_data/split_trackrad.py --mode all \
    --file-paths data/file_path.csv --out-dir data/labels/TrackRAD/thorax_all_for_training
```

This writes `train_cases.csv`, `val_cases.csv` and `test_cases.csv`. The split
depends on the row order of `file_path.csv`, which `get_file_paths.py` sorts by
patient identifier, so the same input gives the same split on every machine.

**4. Preprocess** the sequences into a single `patches.h5`
(`patches.h5[identifier][case]` → array of shape `(H, W, T)`): each sequence is
resampled to 224×224 pixels and 0.25 s between frames, N4 bias-corrected and
intensity-normalized. The settings, including the output folder and the path
to `file_path.csv`, are set in the `__main__` block at the bottom of
`utils/patches/patch_generator.py`; edit them, then run it from its folder:

```bash
cd utils/patches && python patch_generator.py
```

The resulting directory is what `--data_path` expects for training and
inference. The `*_cases.csv` files are read from the same directory by default;
set `data.case_dir` in the config (or pass `--case_dir` to `predict_cinemri.py`
and `demo_cinemri.py`) to use the ones from step 3 instead.

## License

The code in this repository is licensed under the
[Apache License 2.0](LICENSE), except for the files in `patches/`: they are
modifications of MCVD and remain under MCVD's
[MIT License](https://github.com/voletiv/mcvd-pytorch/blob/master/LICENSE)
(Copyright (c) 2022 Vikram Voleti). MCVD itself is not distributed here.

The TrackRAD2025 data is not part of this repository and has its own license
(CC-BY-NC-4.0, non-commercial use only).

## Acknowledgements

The diffusion model, training loop and sampling code come from
[MCVD](https://github.com/voletiv/mcvd-pytorch) (MIT License). If you use this
code, please also cite the MCVD paper:

```bibtex
@inproceedings{voleti2022MCVD,
  author    = {Voleti, Vikram and Jolicoeur-Martineau, Alexia and Pal, Christopher},
  title     = {MCVD: Masked Conditional Video Diffusion for Prediction, Generation, and Interpolation},
  url       = {https://arxiv.org/abs/2205.09853},
  booktitle = {(NeurIPS) Advances in Neural Information Processing Systems},
  year      = {2022}
}
```
