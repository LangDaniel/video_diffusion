"""Patient-level train/val/test split of the TrackRAD2025 cine-MRI cases.

Only thorax patients are used for validation and test. The split is stratified
by acquisition center and by the (binned) shortest and longest sequence
duration per patient, with a fixed seed, so it is reproducible.

Two modes (formerly split_TrackRAD_thorax.ipynb / split_TrackRAD_all_cases.ipynb):
    thorax  -- train/val/test contain thorax patients only
    all     -- same val/test patients, but all non-thorax patients are added to train

Input: a CSV with one row per cine sequence and the columns
    identifier, case, image_path, rate, region, n_frames, spatial_size, spatial_spacing
(produced by utils/get_file_paths.ipynb).

Output: <out-dir>/{train,val,test}_cases.csv, as read by cine_diffusion's data loader
(config option data.case_dir / --case_dir).

Usage:
    python utils/split_data/split_trackrad.py --mode thorax \
        --file-paths data/file_path.csv --out-dir data/labels/TrackRAD/thorax_only
    python utils/split_data/split_trackrad.py --mode all \
        --file-paths data/file_path.csv --out-dir data/labels/TrackRAD/thorax_all_for_training

Requires: pip install pandas numpy scikit-learn
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CENTERS = "ABCDEF"


def round_to_base(value, base, maximum):
    value = min(value, maximum)
    return round(value / base) * base


def patient_table(df, patient_ids):
    """One row per patient: center and min/max sequence duration in seconds."""
    rows = []
    for pid in patient_ids:
        sub_df = df[df["identifier"] == pid]
        rows.append({
            "identifier": pid,
            "center": pid[0],
            "max_time": sub_df["time_frame"].max(),
            "min_time": sub_df["time_frame"].min(),
        })
    return pd.DataFrame(rows, columns=["identifier", "center", "max_time", "min_time"])


def stratification_labels(patient_df, min_count=4):
    """Combine center and binned durations into one label; rare labels are merged into 0."""
    center = patient_df["center"].map({k: i for i, k in enumerate(CENTERS)})
    max_time = patient_df["max_time"].apply(lambda x: round_to_base(x, 500, 2000)).astype(int)
    min_time = patient_df["min_time"].apply(lambda x: round_to_base(x, 25, 100)).astype(int)

    labels = 10 * max_time + 1000 * min_time + center
    rare = {key: 0 for key, count in labels.value_counts().items() if count < min_count}
    return labels.replace(rare)


def split_patients(patient_df, labels, n_val, n_test, seed):
    from sklearn.model_selection import StratifiedShuffleSplit

    gen = StratifiedShuffleSplit(n_splits=1, test_size=n_test, random_state=seed)
    trainval_idx, test_idx = next(gen.split(patient_df, labels))
    test_ids = patient_df.iloc[test_idx]["identifier"].values
    trainval_df = patient_df.iloc[trainval_idx].reset_index(drop=True)
    trainval_labels = labels.iloc[trainval_idx].reset_index(drop=True)

    gen = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=seed)
    train_idx, val_idx = next(gen.split(trainval_df, trainval_labels))
    train_ids = trainval_df.iloc[train_idx]["identifier"].values
    val_ids = trainval_df.iloc[val_idx]["identifier"].values
    return train_ids, val_ids, test_ids


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["thorax", "all"], required=True,
                   help="thorax: thorax patients only; all: also put non-thorax patients in train")
    p.add_argument("--file-paths", type=Path, default=Path("data/file_path.csv"),
                   help="CSV listing all cine sequences (default: data/file_path.csv)")
    p.add_argument("--out-dir", type=Path, required=True, help="where to write the *_cases.csv files")
    p.add_argument("--n-val", type=int, default=15, help="number of validation patients")
    p.add_argument("--n-test", type=int, default=15, help="number of test patients")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true", help="overwrite existing split files")
    args = p.parse_args()

    df = pd.read_csv(args.file_paths)
    if args.mode == "thorax":
        df = df[df["region"] == "thorax"].reset_index(drop=True)
    df["time_frame"] = (1 / df["rate"]) * df["n_frames"]  # sequence duration in seconds

    thorax_ids = df[df["region"] == "thorax"]["identifier"].unique()
    non_thorax_ids = df[df["region"] != "thorax"]["identifier"].unique()
    assert not np.intersect1d(thorax_ids, non_thorax_ids).size, "patient listed with multiple regions"

    patient_df = patient_table(df, thorax_ids)
    labels = stratification_labels(patient_df)
    train_ids, val_ids, test_ids = split_patients(patient_df, labels, args.n_val, args.n_test, args.seed)
    if args.mode == "all":
        train_ids = np.concatenate([train_ids, non_thorax_ids])

    out_files = {split: args.out_dir / f"{split}_cases.csv" for split in ("train", "val", "test")}
    existing = [f for f in out_files.values() if f.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"{existing[0]} exists; pass --overwrite to replace it")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for split, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        split_df = df[df["identifier"].isin(ids)]
        split_df.to_csv(out_files[split], index=False)
        print(f"{split}: {len(ids)} patients, {len(split_df)} sequences -> {out_files[split]}")


if __name__ == "__main__":
    main()
