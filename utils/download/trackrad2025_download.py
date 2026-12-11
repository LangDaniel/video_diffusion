"""Download the TrackRAD2025 cine-MRI dataset from the Hugging Face Hub.

The dataset (CC-BY-NC-4.0) is public: https://huggingface.co/datasets/LMUK-RADONC-PHYS-RES/TrackRAD2025
The full training set is several hundred GB; use --allow-patterns to fetch a subset.

Usage:
    python utils/download/trackrad2025_download.py --local-dir /path/to/TrackRAD2025

    # only the labeled training cases
    python utils/download/trackrad2025_download.py --local-dir /path/to/TrackRAD2025 \
        --allow-patterns "trackrad2025_labeled_training_data/*"

Requires: pip install huggingface_hub
"""

import argparse

REPO_ID = "LMUK-RADONC-PHYS-RES/TrackRAD2025"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--local-dir", required=True, help="target directory for the dataset")
    p.add_argument("--allow-patterns", nargs="*", default=None,
                   help="only download files matching these glob patterns (default: everything)")
    p.add_argument("--max-workers", type=int, default=8, help="parallel download threads")
    args = p.parse_args()

    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=args.local_dir,
        allow_patterns=args.allow_patterns,
        max_workers=args.max_workers,
    )
    print(f"Dataset downloaded to {path}")


if __name__ == "__main__":
    main()
