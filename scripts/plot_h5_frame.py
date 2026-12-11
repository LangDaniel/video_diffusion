#!/usr/bin/env python
"""Save a random frame from a CineMRI .h5 file as a PNG.

Works on patches.h5 (``<identifier>/<case>`` -> (H, W, T)) as well as
predictions.h5 (``<identifier>/<case>/{pred,real,cond}`` -> (H, W, T)): every
dataset with ndim >= 3 is a candidate, and the frame is taken along the last
(time) axis.

Example:

    scripts/plot_h5_frame.py /mnt/.../patches/thorax_size_168_.../patches.h5 \
        --out example_frame.png
    scripts/plot_h5_frame.py patches.h5 --key A_061/3 --frame 100
"""

import argparse
import random

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("h5_path", help="path to a .h5 file (or a directory containing patches.h5)")
    p.add_argument("--out", default="example_frame.png", help="output png path")
    p.add_argument("--key", default=None,
                   help="dataset path inside the file, e.g. A_061/3 (default: random)")
    p.add_argument("--frame", type=int, default=None, help="frame index (default: random)")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def video_datasets(ff):
    keys = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.ndim >= 3:
            keys.append(name)

    ff.visititems(visit)
    return keys


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    path = args.h5_path
    if not path.endswith((".h5", ".hdf5")):
        path = f"{path.rstrip('/')}/patches.h5"

    with h5py.File(path, "r") as ff:
        if args.key is None:
            keys = video_datasets(ff)
            if not keys:
                raise SystemExit(f"no datasets with ndim >= 3 in {path}")
            key = rng.choice(keys)
        else:
            key = args.key
        ds = ff[key]
        n_frames = ds.shape[-1]
        frame = rng.randrange(n_frames) if args.frame is None else args.frame
        img = ds[..., frame]

    # (C, H, W) multi-channel predictions: show the first channel
    if img.ndim == 3:
        img = img[0]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img, cmap="gray")
    ax.set_title(f"{key}  frame {frame}/{n_frames - 1}", fontsize=10)
    ax.axis("off")
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"{path}:{key} frame {frame} shape {img.shape} "
          f"range [{img.min():.3f}, {img.max():.3f}] -> {args.out}")


if __name__ == "__main__":
    main()
