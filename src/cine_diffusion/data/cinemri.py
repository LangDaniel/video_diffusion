# CineMRI dataset for MCVD. Lives outside src/mcvd-pytorch so that the clone stays pristine;
# registered into MCVD's datasets package at runtime by cine_diffusion.mcvd_patch.
import os

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class CineMRIDataset(Dataset):

    def __init__(self, data_dir, frames_per_sample=5, image_size=224, train=True, random_time=True,
                 random_horizontal_flip=True, total_videos=-1, with_target=True, min_n_frames=False,
                 case_dir=None):

        # CineMRI (data_dir)
        # |-- patches.h5          # h5py.File[identifier][case] -> array of shape (H, W, T)
        # CineMRI (case_dir, defaults to data_dir)
        # |-- train_cases.csv     # columns: identifier, case, n_frames
        # |-- val_cases.csv

        self.data_dir = data_dir
        self.case_dir = case_dir if case_dir is not None else data_dir
        self.patch_file = os.path.join(data_dir, 'patches.h5')
        self.frames_per_sample = frames_per_sample
        self.image_size = image_size
        self.size = (image_size, image_size, frames_per_sample)  # (H, W, T)
        self.train = train
        self.random_time = random_time
        self.random_horizontal_flip = random_horizontal_flip
        self.total_videos = total_videos            # If we wish to restrict total number of videos (e.g. for val)
        self.with_target = with_target

        case_file = os.path.join(self.case_dir, 'train_cases.csv' if train else 'val_cases.csv')
        self.case_df = pd.read_csv(case_file)

        if min_n_frames:
            n = len(self.case_df)
            self.case_df = self.case_df[self.case_df['n_frames'] >= min_n_frames]
            print(f'removed {n - len(self.case_df)} cases based on min_n_frames set to {min_n_frames}')

        if not len(self.case_df):
            raise ValueError('no cases were found: check label naming')

        if train:
            self.case_df = self.case_df.sample(frac=1, random_state=42)
        else:
            self.case_df = self.case_df.sort_values(by=['identifier'])
        self.case_df = self.case_df.reset_index(drop=True)

        print(f"Dataset length: {self.__len__()}")

    def __len__(self):
        return self.total_videos if self.total_videos > 0 else len(self.case_df)

    @staticmethod
    def _to_slice(shape):
        return tuple(np.s_[:shp] for shp in shape)

    @staticmethod
    def _zero_pad(img, shape):
        # zero pad if smaller than `shape` along any axis
        padw = np.zeros((img.ndim, 2), dtype=int)
        for ax in range(img.ndim):
            diff = shape[ax] - img.shape[ax]
            if diff < 0:
                continue
            padw[ax] = (int(np.ceil(diff / 2)), diff // 2)
        if padw.any():
            img = np.pad(img, pad_width=padw)
        return img

    @staticmethod
    def _random_crop(data, size):
        slz = []
        for i in range(len(size)):
            high = data.shape[i] - size[i]
            if high > 0:
                init = np.random.randint(0, high)
                slz.append(np.s_[init:init + size[i]])
            else:
                slz.append(np.s_[:])
        return data[tuple(slz)]

    def _get_case(self, pid, case):
        with h5py.File(self.patch_file, 'r') as f:
            data = f[str(pid)][str(case)][()]
        return data

    def __getitem__(self, index):
        row = self.case_df.loc[index % len(self.case_df)]
        data = self._get_case(row['identifier'], row['case'])  # (H, W, T)
        data = self._zero_pad(data, self.size)

        if self.random_time:
            data = self._random_crop(data, self.size)
        else:
            data = data[self._to_slice(self.size)]

        # per-case min-max normalize raw intensities to [0, 1]
        data = data.astype(np.float32)
        data_min, data_max = data.min(), data.max()
        if data_max > data_min:
            data = (data - data_min) / (data_max - data_min)

        if self.random_horizontal_flip and np.random.randint(2) == 0:
            data = np.flip(data, axis=1).copy()  # flip W

        # (H, W, T) grayscale -> (T, C, H, W)
        frames = torch.from_numpy(data).permute(2, 0, 1).unsqueeze(1)

        if self.with_target:
            return frames, torch.tensor(1)
        else:
            return frames
