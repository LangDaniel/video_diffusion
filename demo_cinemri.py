#!/usr/bin/env python
"""Predict one cine-MRI sequence with a trained MCVD checkpoint and plot it.

A minimal, single-sample counterpart to predict_cinemri.py (which runs over a
whole split and writes HDF5). Takes one sequence from the validation split,
conditions on its first ``data.num_frames_cond`` frames, samples the next
``data.num_frames`` frames and saves two figures to --output_dir:

    demo_frames.png      rows: conditioning frames | ground truth | prediction
    demo_motion.png      last minus first predicted frame, for prediction and
                         ground truth (shows how much motion was predicted)

Example:

    ./demo_cinemri.py \
        --ckpt_path experiments/cinemri_025_2/logs/checkpoint_30000.pt \
        --data_path /path/to/patches/thorax_size_224_.../ \
        --case_dir  data/labels/TrackRAD/thorax_only/ \
        --output_dir demo_output
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
MCVD_DIR = os.path.join(ROOT, "src", "mcvd-pytorch")

# Same JIT toolchain workaround as train_cinemri.py: nvcc reads this env var, so
# the upfirdn2d/fused_bias_act extensions build with a g++ CUDA accepts.
os.environ.setdefault("NVCC_PREPEND_FLAGS", "-ccbin g++-10")


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_path", required=True,
                   help="checkpoint .pt; its config.yml must sit next to it")
    p.add_argument("--data_path", required=True, help="directory containing patches.h5")
    p.add_argument("--case_dir", default=None,
                   help="directory with val_cases.csv (default: the checkpoint's data.case_dir)")
    p.add_argument("--index", type=int, default=0, help="which sample of the validation set to use")
    p.add_argument("--subsample", type=int, default=100, help="number of sampling steps")
    p.add_argument("--output_dir", default="demo_output", help="where the figures are written")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--show", action="store_true", help="also open the figures in a window")
    p.add_argument("--device", default=None, help="default: cuda if available")
    return p.parse_args(argv)


def frames(batch_item, channels):
    """(C*T, H, W) tensor -> (T, H, W) numpy array of the first channel."""
    arr = batch_item.detach().cpu().float().numpy()
    return arr.reshape(arr.shape[0] // channels, channels, *arr.shape[1:])[:, 0]


def plot_frames(rows, path):
    import matplotlib.pyplot as plt

    n_cols = max(len(r) for r in rows.values())
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(1.6 * n_cols, 1.8 * len(rows)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for r, (name, seq) in enumerate(rows.items()):
        for t, img in enumerate(seq):
            axes[r, t].imshow(img, cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_title(name, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    return fig


def plot_motion(real, pred, path):
    import matplotlib.pyplot as plt

    diffs = {"prediction": pred[-1] - pred[0], "ground truth": real[-1] - real[0]}
    lim = max(abs(d).max() for d in diffs.values())
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, (name, d) in zip(axes, diffs.items()):
        im = ax.imshow(d, cmap="coolwarm", vmin=-lim, vmax=lim)
        ax.set_title(f"{name}: last - first frame")
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(path, dpi=120)
    return fig


def main(argv):
    args = parse_args(argv)

    if not os.path.isdir(MCVD_DIR):
        sys.exit(f"{MCVD_DIR} not found - run scripts/setup_mcvd.sh first")

    # MCVD's modules import each other as top-level packages (datasets, runners,
    # models), so its root has to be on sys.path; this repo's src/ provides
    # cine_diffusion when it is not pip-installed.
    sys.path.insert(0, os.path.join(ROOT, "src"))
    sys.path.insert(0, MCVD_DIR)

    import numpy as np
    import torch

    # Must happen before `runners` is imported: ncsn_runner does
    # `from datasets import get_dataset`, binding the name at import time.
    import datasets as mcvd_datasets
    from cine_diffusion.mcvd_patch import register_cinemri
    register_cinemri(mcvd_datasets)

    from load_model_from_ckpt import get_sampler, init_samples, load_model
    from runners.ncsn_runner import conditioning_fn

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device) if args.device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

    # Load model checkpoint
    scorenet, config = load_model(os.path.abspath(args.ckpt_path), device)
    sampler = get_sampler(config)
    if args.case_dir:
        config.data.case_dir = os.path.abspath(args.case_dir)

    # Load one validation sequence and split it into conditioning / target frames
    _, test_dataset = mcvd_datasets.get_dataset(args.data_path, config,
                                                video_frames_pred=config.data.num_frames)
    test_x, _ = test_dataset[args.index]
    test_x = mcvd_datasets.data_transform(config, test_x.unsqueeze(0))
    # prob_mask_* = 0: at inference the conditioning frames are never dropped
    real, cond, cond_mask = conditioning_fn(config, test_x, num_frames_pred=config.data.num_frames,
                                            prob_mask_cond=0.0, prob_mask_future=0.0)

    # Predict: start from noise and run the sampler conditioned on the past frames
    init = init_samples(len(real), config)
    with torch.no_grad():
        pred = sampler(init, scorenet, cond=cond, cond_mask=cond_mask,
                       subsample=args.subsample, verbose=True)

    # pred comes back already in image range [0, 1]; real and cond do not
    real = mcvd_datasets.inverse_data_transform(config, real)
    cond = mcvd_datasets.inverse_data_transform(config, cond)

    channels = config.data.channels
    cond, real, pred = (frames(x[0], channels) for x in (cond, real, pred))
    print(f"conditioning {cond.shape}, ground truth {real.shape}, prediction {pred.shape}")

    os.makedirs(args.output_dir, exist_ok=True)
    frames_path = os.path.join(args.output_dir, "demo_frames.png")
    motion_path = os.path.join(args.output_dir, "demo_motion.png")
    plot_frames({"conditioning": cond, "ground truth": real, "prediction": pred}, frames_path)
    plot_motion(real, pred, motion_path)
    print(f"wrote {frames_path} and {motion_path}")

    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1:])
