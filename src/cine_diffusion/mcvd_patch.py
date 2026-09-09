"""Register the CineMRI dataset into MCVD without editing the MCVD checkout.

MCVD selects datasets in ``datasets/__init__.py``: a module-level ``DATASETS``
list that ``get_dataset()`` asserts against, and an if/elif chain that builds the
train/test pair. Instead of patching that file (which would dirty the clone), we
mutate the imported module:

* ``DATASETS`` is a list, so ``.append`` is visible to the assert in-place.
* ``get_dataset`` is wrapped, falling through to the original for every other
  dataset.

Ordering matters. ``runners/ncsn_runner.py`` does ``from datasets import
get_dataset``, which binds the name at import time, so :func:`register_cinemri`
must run *before* ``runners`` (or ``main``) is imported. train_cinemri.py does
this.
"""

import os


def register_cinemri(mcvd_datasets):
    """Teach an imported MCVD ``datasets`` module about ``dataset: CINEMRI``."""
    from torch.utils.data import Subset

    from cine_diffusion.data.cinemri import CineMRIDataset

    if "CINEMRI" in mcvd_datasets.DATASETS:  # already registered
        return

    mcvd_datasets.DATASETS.append("CINEMRI")
    original_get_dataset = mcvd_datasets.get_dataset

    def get_dataset(data_path, config, video_frames_pred=0, start_at=0):
        if config.data.dataset.upper() != "CINEMRI":
            return original_get_dataset(data_path, config, video_frames_pred, start_at)

        # CineMRI (data_path)
        # |-- patches.h5
        # CineMRI (config.data.case_dir, defaults to data_path)
        # |-- train_cases.csv
        # |-- val_cases.csv
        frames_per_sample = (config.data.num_frames_cond
                             + getattr(config.data, "num_frames_future", 0)
                             + video_frames_pred)
        case_dir = getattr(config.data, "case_dir", None) or None  # "" (yaml default) means "same as data_path"

        dataset = CineMRIDataset(data_path, frames_per_sample=frames_per_sample,
                                 image_size=config.data.image_size, train=True,
                                 random_time=True, random_horizontal_flip=config.data.random_flip,
                                 min_n_frames=getattr(config.data, "min_n_frames", False),
                                 case_dir=case_dir)
        test_dataset = CineMRIDataset(data_path, frames_per_sample=frames_per_sample,
                                      image_size=config.data.image_size, train=False,
                                      random_time=False, random_horizontal_flip=False,
                                      total_videos=256,
                                      min_n_frames=getattr(config.data, "min_n_frames", False),
                                      case_dir=case_dir)

        # tail of the upstream get_dataset()
        subset_num = getattr(config.data, "subset", -1)
        if subset_num > 0:
            dataset = Subset(dataset, list(range(subset_num)))

        test_subset_num = getattr(config.data, "test_subset", -1)
        if test_subset_num > 0:
            test_dataset = Subset(test_dataset, list(range(test_subset_num)))

        return dataset, test_dataset

    mcvd_datasets.get_dataset = get_dataset
