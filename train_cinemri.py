#!/usr/bin/env python
"""Launcher for MCVD on the CineMRI dataset.

Keeps src/mcvd-pytorch a pristine upstream clone: the dataset class, the config
and the g++ toolchain workaround all live in this repo and are injected here.
The one change that cannot be injected (best-checkpoint saving inside
NCSNRunner.train) is applied to the clone by scripts/setup_mcvd.sh.

All arguments are forwarded verbatim to MCVD's main.py, e.g.

    ./train_cinemri.py --config configs/cinemri224_big.yml --data_path ... --exp ... --ni
"""

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
MCVD_DIR = os.path.join(ROOT, "src", "mcvd-pytorch")

# Replaces the extra_cuda_cflags=["-ccbin", "g++-10"] edit in
# models/better/op/upfirdn2d.py: nvcc picks up flags from this env var, so the
# JIT extension build uses the g++ that CUDA accepts.
os.environ.setdefault("NVCC_PREPEND_FLAGS", "-ccbin g++-10")


def main(argv):
    if not os.path.isdir(MCVD_DIR):
        sys.exit(f"{MCVD_DIR} not found - run scripts/setup_mcvd.sh first")

    # MCVD's modules import each other as top-level packages (datasets, runners,
    # models), so its root has to be on sys.path; this repo's src/ provides
    # cine_diffusion when it is not pip-installed.
    sys.path.insert(0, os.path.join(ROOT, "src"))
    sys.path.insert(0, MCVD_DIR)

    # Must happen before `runners` is imported: ncsn_runner does
    # `from datasets import get_dataset`, binding the name at import time.
    import datasets as mcvd_datasets

    from cine_diffusion.mcvd_patch import register_cinemri
    register_cinemri(mcvd_datasets)

    # main.py resolves --config relative to the cwd and writes JIT build
    # artifacts under its own tree.
    argv = [os.path.abspath(a) if a.endswith((".yml", ".yaml")) else a for a in argv]
    os.chdir(MCVD_DIR)

    sys.argv = ["main.py", *argv]
    runpy.run_path(os.path.join(MCVD_DIR, "main.py"), run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
