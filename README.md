# cine_diffusion

MCVD ([voletiv/mcvd-pytorch](https://github.com/voletiv/mcvd-pytorch)) applied to cine MRI.

## Layout

The upstream MCVD checkout at `src/mcvd-pytorch/` is a **pristine clone** and is
gitignored. Everything CineMRI-specific lives in this repo:

| Path | What |
| --- | --- |
| `configs/cinemri224_big.yml` | MCVD config; `main.py` opens `--config` as a plain path, so it does not need to sit in the clone |
| `src/cine_diffusion/data/cinemri.py` | `CineMRIDataset` |
| `src/cine_diffusion/mcvd_patch.py` | registers `dataset: CINEMRI` into MCVD's `datasets` module at runtime |
| `train_cinemri.py` | launcher: sets up `sys.path`, applies the registration, then runs MCVD's `main.py` |
| `train_cinemri.sh` | thin wrapper holding the run settings for the current experiment |
| `patches/` | the one change that cannot be injected from outside, applied to the clone by the setup script |
| `utils/` | data preparation (patch extraction, registration, splits, ...) |

## Setup

```bash
uv sync
./scripts/setup_mcvd.sh     # clone MCVD at the pinned commit + apply patches/
```

`scripts/setup_mcvd.sh` is idempotent; re-run it after changing anything in `patches/`.

## Training

```bash
./train_cinemri.sh
```

or call the launcher directly with any MCVD `main.py` arguments:

```bash
./train_cinemri.py --config configs/cinemri224_big.yml --data_path <dir with patches.h5> --exp experiments/foo --ni
```

## Why it is split this way

Only three things ever needed to change inside MCVD, and two of them can be
injected from outside:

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

## Data

The datasets themselves live outside the repo entirely, on `/mnt/IML-Proj/...`
(`--data_path`, a directory containing `patches.h5`). The case lists
(`train_cases.csv` / `val_cases.csv`) default to that same directory, or set
`data.case_dir` in the config to point elsewhere.
