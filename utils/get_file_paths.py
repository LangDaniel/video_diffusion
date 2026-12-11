"""Index all TrackRAD2025 cine-MRI sequences into one CSV.

Walks <data-dir>/<patient>/images/*.mha and writes one row per sequence with
    identifier, case, image_path, rate, region, n_frames, spatial_size, spatial_spacing
Frame rate and scanned region come from the frame-rate*.json / scanned-region*.json
files next to each image; size and spacing are read from the .mha header only
(no pixel data is loaded, so this is fast).

The output is the input to utils/split_data/split_trackrad.py.

Usage:
    python utils/get_file_paths.py \
        --data-dir /path/to/TrackRAD2025/trackrad2025_unlabeled_training_data \
        --out data/file_path.csv

Note: the patient split depends on the row order of this CSV. Patients are sorted
by identifier by default so the result is identical on every machine; --unsorted
keeps the file system's directory order instead (which the original notebook used).
"""

import argparse
import json
from pathlib import Path

import pandas as pd

COLUMNS = ["identifier", "case", "image_path", "rate", "region", "n_frames", "spatial_size", "spatial_spacing"]


def read_json(path):
    with open(path) as f:
        return json.load(f)


def read_mha_header(path):
    """Parse the text header of a MetaImage (.mha) file, stopping before the pixel data."""
    header = {}
    with open(path, "rb") as f:
        for line in f:
            line = line.decode("utf-8").strip()
            if " = " in line:
                key, value = line.split(" = ", 1)
                header[key] = value
            if line.startswith("ElementDataFile"):
                break
    return header


def header_info(path):
    """Number of frames and in-plane size/spacing. Images are stored as (frames, H, W)."""
    header = read_mha_header(path)
    size = [int(i) for i in header["DimSize"].split()]
    spacing = [float(i) for i in header["ElementSpacing"].split()]
    if size[1] != size[2]:
        print(f"warning: non-square spatial size {size[1:]} in {path}")
    if spacing[1] != spacing[2]:
        print(f"warning: anisotropic spatial spacing {spacing[1:]} in {path}")
    return {"n_frames": size[0], "spatial_size": size[1], "spatial_spacing": spacing[1]}


def index_dataset(data_dir, sort=True):
    rows = []
    case_folders = [p for p in data_dir.iterdir() if p.is_dir()]
    if sort:
        case_folders.sort(key=lambda p: p.name)
    for case_folder in case_folders:
        pid = case_folder.name
        for image_file in sorted((case_folder / "images").iterdir()):
            # A_033_frames.mha -> "", A_033_frames2.mha -> "2"
            suffix = image_file.stem.split("_")[-1][len("frames"):]
            rows.append({
                "identifier": pid,
                "case": int(suffix) if suffix else 1,
                "image_path": image_file,
                "rate": read_json(case_folder / f"frame-rate{suffix}.json"),
                "region": read_json(case_folder / f"scanned-region{suffix}.json"),
                **header_info(image_file),
            })
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True,
                   help="folder containing one subfolder per patient, e.g. .../trackrad2025_unlabeled_training_data")
    p.add_argument("--out", type=Path, default=Path("data/file_path.csv"),
                   help="output CSV (default: data/file_path.csv)")
    p.add_argument("--unsorted", action="store_true",
                   help="keep directory order instead of sorting patients by identifier")
    args = p.parse_args()

    df = index_dataset(args.data_dir, sort=not args.unsorted)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{df['identifier'].nunique()} patients, {len(df)} sequences -> {args.out}")


if __name__ == "__main__":
    main()
