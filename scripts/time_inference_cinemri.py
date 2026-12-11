#!/usr/bin/env python
"""Time MCVD inference on a single CineMRI case.

Loads one case exactly as predict_cinemri.py does (first ``num_frames_cond``
frames as condition), moves it to the device, and only then starts timing, so
data loading, the h5 read and the host->device copy are excluded. Measured:

    sampling   one full sampler call (all denoising steps) for the case
               (repeated --batch_size times to measure throughput),
               bracketed by cuda.synchronize
    forward    every score-network forward inside that call, via CUDA events
               on forward hooks; mean/std per call and the number of calls

Warm-up runs come first (cuDNN autotuning, JIT-compiled CUDA extensions,
allocator growth) and are not counted.

Example:

    scripts/time_inference_cinemri.py \
        --ckpt_path experiments/submit/train_on_all/cinemri_025_epochs/logs/checkpoint_55000.pt \
        --data_path /mnt/IML-Proj/public_datasets/TrackRAD2025/patches/all_cases_size_224_temp_space_0d25_scale_0d5-99d5_to_0-1/ \
        --case_dir data/labels/TrackRAD/thorax_all_for_training/ \
        --split test --subsample 200
"""

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MCVD_DIR = os.path.join(ROOT, "src", "mcvd-pytorch")

# Same JIT toolchain workaround as predict_cinemri.py.
os.environ.setdefault("NVCC_PREPEND_FLAGS", "-ccbin g++-10")


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_path", required=True,
                   help="checkpoint .pt; its config.yml must sit next to it")
    p.add_argument("--data_path", required=True, help="directory containing patches.h5")
    p.add_argument("--case_dir", default=None,
                   help="directory with <split>_cases.csv (default: the checkpoint's "
                        "data.case_dir)")
    p.add_argument("--split", default="val", choices=["val", "test", "train"])
    p.add_argument("--identifier", default=None, help="e.g. A_061 (default: --index)")
    p.add_argument("--case", default=None, help="case within --identifier, e.g. 3")
    p.add_argument("--index", type=int, default=0, help="row of the split's case list")
    p.add_argument("--subsample", type=int, default=None,
                   help="DDPM sampling steps; default: config.sampling.subsample")
    p.add_argument("--batch_size", type=int, default=1,
                   help="copies of the case sampled together (throughput)")
    p.add_argument("--warmup", type=int, default=1, help="untimed sampler runs")
    p.add_argument("--repeats", type=int, default=3, help="timed sampler runs")
    p.add_argument("--sampler", default="ddpm", choices=["ddpm", "ddim"],
                   help="ddim reuses the DDPM-trained weights; it is deterministic and "
                        "usually holds up better at few --subsample steps")
    p.add_argument("--precision", default="fp32", choices=["fp32", "bf16", "fp16"],
                   help="dtype of the score network's forward pass (autocast); the "
                        "sampler's update arithmetic always stays fp32")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default=None, help="default: cuda if available")
    return p.parse_args(argv)


class ForwardTimer:
    """CUDA-event timing of every forward call of a module."""

    def __init__(self, module):
        import torch
        self.torch = torch
        self.events = []
        self.enabled = False
        self.handles = [module.register_forward_pre_hook(self._pre),
                        module.register_forward_hook(self._post)]

    def _pre(self, module, inputs):
        if self.enabled:
            start = self.torch.cuda.Event(enable_timing=True)
            start.record()
            self.events.append([start, None])

    def _post(self, module, inputs, output):
        if self.enabled:
            end = self.torch.cuda.Event(enable_timing=True)
            end.record()
            self.events[-1][1] = end

    def pop_ms(self):
        self.torch.cuda.synchronize()
        times = [s.elapsed_time(e) for s, e in self.events]
        self.events = []
        return times


def main(argv):
    args = parse_args(argv)

    if not os.path.isdir(MCVD_DIR):
        sys.exit(f"{MCVD_DIR} not found - run scripts/setup_mcvd.sh first")
    sys.path.insert(0, os.path.join(ROOT, "src"))
    sys.path.insert(0, MCVD_DIR)

    import numpy as np
    import pandas as pd
    import torch

    from cine_diffusion.data.cinemri import CineMRIDataset
    from cine_diffusion.inference import build_sampler, with_precision
    from datasets import data_transform
    from load_model_from_ckpt import init_samples, load_model
    from runners.ncsn_runner import conditioning_fn

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device) if args.device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if device.type != "cuda":
        sys.exit("timing uses CUDA events; run on a GPU")

    scorenet, config = load_model(os.path.abspath(args.ckpt_path), device)
    sampler = build_sampler(config, args.sampler)
    scorenet = with_precision(scorenet, args.precision)
    if args.case_dir:
        config.data.case_dir = os.path.abspath(args.case_dir)

    n_cond = config.data.num_frames_cond
    n_pred = config.data.num_frames
    n_future = getattr(config.data, "num_frames_future", 0)
    subsample = args.subsample if args.subsample is not None else getattr(
        config.sampling, "subsample", None)
    min_n_frames = getattr(config.data, "min_n_frames", False)

    # --- data (untimed) ----------------------------------------------------
    dataset = CineMRIDataset(
        os.path.abspath(args.data_path),
        frames_per_sample=n_cond + n_future + n_pred,
        image_size=config.data.image_size,
        train=False,
        random_time=False,
        random_horizontal_flip=False,
        total_videos=-1,
        min_n_frames=min_n_frames,
        case_dir=getattr(config.data, "case_dir", None) or None,
    )
    if args.split != "val":
        case_df = pd.read_csv(os.path.join(dataset.case_dir, f"{args.split}_cases.csv"))
        if min_n_frames:
            case_df = case_df[case_df["n_frames"] >= min_n_frames]
        dataset.case_df = case_df.sort_values(by=["identifier"]).reset_index(drop=True)

    if args.identifier is not None:
        match = dataset.case_df[dataset.case_df["identifier"].astype(str) == args.identifier]
        if args.case is not None:
            match = match[match["case"].astype(str) == args.case]
        if match.empty:
            sys.exit(f"{args.identifier}/{args.case} not in the {args.split} split")
        index = dataset.case_df.index.get_loc(match.index[0])
    else:
        index = args.index
    row = dataset.case_df.iloc[index]

    x, _ = dataset[index]
    x = data_transform(config, x.unsqueeze(0))
    real, cond, cond_mask = conditioning_fn(config, x, num_frames_pred=n_pred,
                                            prob_mask_cond=0.0, prob_mask_future=0.0)
    cond = cond.repeat(args.batch_size, *[1] * (cond.dim() - 1)).to(device)
    if cond_mask is not None:
        cond_mask = cond_mask.repeat(args.batch_size, *[1] * (cond_mask.dim() - 1)).to(device)

    print(f"case {row['identifier']}/{row['case']} | cond {n_cond} -> pred {n_pred} "
          f"frames | {config.data.image_size}px | {args.sampler} {subsample} steps | "
          f"{args.precision} | batch {args.batch_size} | "
          f"{torch.cuda.get_device_name(device)}")

    # --- timing --------------------------------------------------------------
    timer = ForwardTimer(scorenet)

    def run():
        init = init_samples(args.batch_size, config).to(device)
        with torch.no_grad():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sampler(init, scorenet, cond=cond, cond_mask=cond_mask,
                    subsample=subsample, verbose=False)
            torch.cuda.synchronize()
        return time.perf_counter() - t0

    for i in range(args.warmup):
        print(f"warm-up {i + 1}/{args.warmup}: {run():.2f} s")

    timer.enabled = True
    sample_s, forward_ms = [], []
    for i in range(args.repeats):
        sample_s.append(run())
        fwd = timer.pop_ms()
        forward_ms.extend(fwd)
        print(f"run {i + 1}/{args.repeats}: {sample_s[-1]:.2f} s, "
              f"{len(fwd)} forwards, {np.mean(fwd):.2f} ms/forward")

    sample_s, forward_ms = np.array(sample_s), np.array(forward_ms)
    n_fwd = len(forward_ms) // args.repeats
    print()
    print(f"sampling: {sample_s.mean():.3f} ± {sample_s.std():.3f} s per batch of "
          f"{args.batch_size} = {sample_s.mean() / args.batch_size:.3f} s per case "
          f"({sample_s.mean() / args.batch_size / n_pred * 1e3:.1f} ms per predicted frame)")
    print(f"forward:  {forward_ms.mean():.2f} ± {forward_ms.std():.2f} ms per call, "
          f"{n_fwd} calls per batch = {forward_ms.sum() / args.repeats / 1e3:.3f} s "
          f"({100 * forward_ms.sum() / 1e3 / sample_s.sum():.1f}% of sampling)")
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB")


if __name__ == "__main__":
    main(sys.argv[1:])
