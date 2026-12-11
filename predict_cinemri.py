#!/usr/bin/env python
"""Batch inference for an MCVD checkpoint trained on the CineMRI dataset.

Walks every case of a split, conditions on the *first* ``data.num_frames_cond``
frames of each sequence and draws a single sample of the next
``data.num_frames`` frames. One sample per case, no autoregressive roll-out:
the score network's output has ``channels * num_frames`` channels, so a single
sampler pass predicts exactly that many frames.

Results go into one HDF5 file laid out like the input patches.h5:

    predictions.h5
    |-- <identifier>/<case>/pred    # (H, W, T_pred)   sampled frames
    |-- <identifier>/<case>/real    # (H, W, T_pred)   ground truth
    |-- <identifier>/<case>/cond    # (H, W, T_cond)   conditioning frames

plus a predictions.csv index. Values are float32 in [0, 1] (the sampler's
inverse_data_transform range), matching the dataset's per-case min-max scaling.

The dataset is built directly instead of through ``datasets.get_dataset``:
cine_diffusion.mcvd_patch pins the test split to ``total_videos=256``, which
both truncates and (via the modulo in ``__getitem__``) repeats cases. Inference
needs each case exactly once, and it needs the case_df rows to name the output.

Example:

    ./predict_cinemri.py \
        --ckpt_path experiments/cinemri_025_2/logs/best_checkpoint.pt \
        --data_path /mnt/.../patches/thorax_size_224_.../ \
        --case_dir  data/labels/TrackRAD/thorax_only/ \
        --output_dir experiments/cinemri_025_2/predictions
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
                   help="directory with <split>_cases.csv (default: the checkpoint's "
                        "data.case_dir, which is a training-time path)")
    p.add_argument("--split", default="val", choices=["val", "test", "train"],
                   help="which <split>_cases.csv to run over (default: val, i.e. the "
                        "split MCVD calls test_dataset)")
    p.add_argument("--output_dir", required=True, help="where predictions.h5 is written")
    p.add_argument("--batch_size", type=int, default=None,
                   help="default: config.sampling.batch_size")
    p.add_argument("--num_workers", type=int, default=None,
                   help="default: config.data.num_workers")
    p.add_argument("--subsample", type=int, default=None,
                   help="DDPM sampling steps; default: config.sampling.subsample")
    p.add_argument("--sampler", default="ddpm", choices=["ddpm", "ddim"],
                   help="ddim reuses the DDPM-trained weights; it is deterministic and "
                        "usually holds up better at few --subsample steps")
    p.add_argument("--precision", default="fp32", choices=["fp32", "bf16", "fp16"],
                   help="dtype of the score network's forward pass (autocast); the "
                        "sampler's update arithmetic always stays fp32")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--limit", type=int, default=0,
                   help="only run the first N cases (0 = all); for smoke tests")
    p.add_argument("--overwrite", action="store_true",
                   help="recompute cases already present in predictions.h5 "
                        "(default: skip them, so an interrupted run resumes)")
    p.add_argument("--save_gif", action="store_true",
                   help="also write a cond|real|pred filmstrip gif per case")
    p.add_argument("--device", default=None, help="default: cuda if available")
    return p.parse_args(argv)


def to_hwt(batch_item, channels):
    """(C*T, H, W) torch tensor -> (H, W, T) numpy, or (C, H, W, T) if C > 1."""
    import numpy as np

    arr = batch_item.detach().cpu().float().numpy()
    t = arr.shape[0] // channels
    arr = arr.reshape(t, channels, *arr.shape[1:])   # (T, C, H, W)
    arr = np.transpose(arr, (1, 2, 3, 0))            # (C, H, W, T)
    return arr[0] if channels == 1 else arr


def main(argv):
    args = parse_args(argv)

    if not os.path.isdir(MCVD_DIR):
        sys.exit(f"{MCVD_DIR} not found - run scripts/setup_mcvd.sh first")

    # MCVD's modules import each other as top-level packages (datasets, runners,
    # models), so its root has to be on sys.path; this repo's src/ provides
    # cine_diffusion when it is not pip-installed.
    sys.path.insert(0, os.path.join(ROOT, "src"))
    sys.path.insert(0, MCVD_DIR)

    import h5py
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader, Subset
    from tqdm import tqdm

    from cine_diffusion.data.cinemri import CineMRIDataset
    from cine_diffusion.inference import build_sampler, with_precision
    from datasets import inverse_data_transform, data_transform
    from load_model_from_ckpt import init_samples, load_model
    from runners.ncsn_runner import conditioning_fn

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device) if args.device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

    scorenet, config = load_model(os.path.abspath(args.ckpt_path), device)
    sampler = build_sampler(config, args.sampler)
    scorenet = with_precision(scorenet, args.precision)

    # The config travels with the checkpoint, so its paths point at wherever
    # training ran; the CLI wins.
    if args.case_dir:
        config.data.case_dir = os.path.abspath(args.case_dir)
    if args.num_workers is not None:
        config.data.num_workers = args.num_workers

    n_cond = config.data.num_frames_cond
    n_pred = config.data.num_frames          # single pass predicts exactly this many
    n_future = getattr(config.data, "num_frames_future", 0)
    channels = config.data.channels
    batch_size = args.batch_size or config.sampling.batch_size
    subsample = args.subsample if args.subsample is not None else getattr(
        config.sampling, "subsample", None)

    # train=False reads val_cases.csv; the class has no notion of a third split,
    # so for --split test/train we swap case_df in afterwards, reusing the same
    # filtering and ordering the class applies to the val split.
    dataset = CineMRIDataset(
        os.path.abspath(args.data_path),
        frames_per_sample=n_cond + n_future + n_pred,
        image_size=config.data.image_size,
        train=False,
        random_time=False,               # take the first frames of every case
        random_horizontal_flip=False,
        total_videos=-1,                 # every case exactly once
        min_n_frames=getattr(config.data, "min_n_frames", False),
        case_dir=getattr(config.data, "case_dir", None) or None,
    )
    if args.split != "val":
        case_file = os.path.join(dataset.case_dir, f"{args.split}_cases.csv")
        case_df = pd.read_csv(case_file)
        min_n_frames = getattr(config.data, "min_n_frames", False)
        if min_n_frames:
            case_df = case_df[case_df["n_frames"] >= min_n_frames]
        dataset.case_df = case_df.sort_values(by=["identifier"]).reset_index(drop=True)
        print(f"using {case_file}: {len(dataset.case_df)} cases")

    keys = [(str(r["identifier"]), str(r["case"])) for _, r in dataset.case_df.iterrows()]

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "predictions.h5")

    indices = list(range(len(keys)))
    if not args.overwrite and os.path.exists(out_path):
        with h5py.File(out_path, "r") as f:
            done = {i for i in indices if f"{keys[i][0]}/{keys[i][1]}/pred" in f}
        if done:
            print(f"skipping {len(done)} cases already in {out_path} (--overwrite to redo)")
        indices = [i for i in indices if i not in done]
    if args.limit:
        indices = indices[:args.limit]

    if not indices:
        print("nothing to do")
        return

    print(f"{len(indices)} cases | cond {n_cond} -> pred {n_pred} frames | "
          f"{args.sampler} {subsample} steps | {args.precision} | batch {batch_size} | {device}")

    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False,
                        num_workers=config.data.num_workers, drop_last=False)

    with h5py.File(out_path, "a") as fout:
        cursor = 0
        for x, _ in tqdm(loader, desc="sampling"):
            x = data_transform(config, x)
            # prob_mask_* are 0 at inference: the condition is never dropped, and
            # the future frames (if the model uses any) are the real ones.
            real, cond, cond_mask = conditioning_fn(config, x, num_frames_pred=n_pred,
                                                    prob_mask_cond=0.0,
                                                    prob_mask_future=0.0)
            init = init_samples(len(real), config)
            with torch.no_grad():
                pred = sampler(init, scorenet, cond=cond, cond_mask=cond_mask,
                               subsample=subsample, verbose=False)

            # pred comes back already inverse-transformed; real/cond do not.
            real = inverse_data_transform(config, real)
            cond = inverse_data_transform(config, cond)

            for b in range(len(pred)):
                identifier, case = keys[indices[cursor + b]]
                grp = fout.require_group(f"{identifier}/{case}")
                for name, tensor in (("pred", pred[b]), ("real", real[b]), ("cond", cond[b])):
                    if name in grp:
                        del grp[name]
                    grp.create_dataset(name, data=to_hwt(tensor, channels),
                                       compression="gzip")
                grp.attrs.update(num_frames_cond=n_cond, num_frames_pred=n_pred,
                                 subsample=subsample if subsample is not None else -1,
                                 seed=args.seed, sampler=args.sampler,
                                 precision=args.precision)
                if args.save_gif:
                    write_gif(args.output_dir, identifier, case,
                              cond[b], real[b], pred[b], channels)
            cursor += len(pred)
            fout.flush()

    # from the file, not from `indices`, so a resumed run still indexes everything
    with h5py.File(out_path, "r") as f:
        rows = [{"identifier": i, "case": c} for i in f for c in f[i] if "pred" in f[i][c]]
    pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, "predictions.csv"), index=False)
    print(f"wrote {cursor} cases to {out_path} ({len(rows)} in total)")


def write_gif(output_dir, identifier, case, cond, real, pred, channels):
    """cond frames on the left, then real over pred, as one filmstrip per frame."""
    import numpy as np
    from imageio import mimwrite

    gif_dir = os.path.join(output_dir, "gifs")
    os.makedirs(gif_dir, exist_ok=True)

    c, r, p = (to_hwt(t, channels) for t in (cond, real, pred))
    if c.ndim == 4:                       # (C, H, W, T) -> take the first channel
        c, r, p = c[0], r[0], p[0]
    pad = np.zeros_like(c[..., :1]).repeat(max(0, r.shape[-1] - c.shape[-1]), axis=-1)
    c = np.concatenate([c, pad], axis=-1)[..., :r.shape[-1]]
    strip = np.concatenate([c, r, p], axis=1)          # side by side on W
    frames = [(np.clip(strip[..., t], 0, 1) * 255).astype(np.uint8)
              for t in range(strip.shape[-1])]
    # loop=0 writes the NETSCAPE2.0 block that makes viewers repeat forever
    mimwrite(os.path.join(gif_dir, f"{identifier}_{case}.gif"), frames, fps=8, loop=0)


if __name__ == "__main__":
    main(sys.argv[1:])
