#!/usr/bin/env python
"""Convert the UCF101 videos into MCVD's sharded HDF5 format, in grayscale.

Adapted from src/mcvd-pytorch/datasets/ucf101_convert.py, which stores RGB.
Frames are converted with cv2.cvtColor(..., cv2.COLOR_RGB2GRAY) - the ITU-R
601-2 luma Y = 0.299R + 0.587G + 0.114B, i.e. a weighted sum of all three
channels - before resizing, and written as 2-D (H, W) uint8 arrays instead of
(H, W, 3).

Nothing in the read path needs changing: UCF101Dataset feeds each stored frame
to ``transforms.ToTensor()``, which promotes a 2-D array to a single channel, so
a grayscale shard yields (T, 1, H, W) videos where an RGB one yields (T, 3, H, W).
Set ``data.channels: 1`` in the training config to match.

Pass --color to keep the original RGB behaviour.

Usage:
    ./ucf101_convert.py --out_dir  .../UCF101_224_gray_h5 \\
                        --ucf_dir  .../UCF-101 \\
                        --splits_dir .../ucfTrainTestlist \\
                        --image_size 224

--image_size sets the stored *height*; the width keeps UCF101's 320/240 aspect
(224 -> 224x298). That is deliberate: UCF101Dataset random-crops the width down
to image_size when it reads a frame, so storing square would leave it nothing to
crop and it would emit short, ragged frames.
"""

import argparse
import glob
import os
import sys

import cv2
import imageio
import numpy as np
from PIL import Image
from tqdm import tqdm

# h5.py lives in the MCVD clone, which stays pristine; the original script got it
# from its own directory, this one has to say where to look.
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MCVD_DATASETS_DIR = os.path.join(ROOT, "src", "mcvd-pytorch", "datasets")
sys.path.insert(0, MCVD_DATASETS_DIR)

from h5 import HDF5Maker  # noqa: E402


class UCF101_HDF5Maker(HDF5Maker):

    def create_video_groups(self):
        self.writer.create_group('len')
        self.writer.create_group('data')
        self.writer.create_group('target')

    def add_video_data(self, data, dtype=None):
        data, target = data
        self.writer['len'].create_dataset(str(self.count), data=len(data))
        self.writer['target'].create_dataset(str(self.count), data=target, dtype='uint8')
        self.writer.create_group(str(self.count))
        for i, frame in enumerate(data):
            self.writer[str(self.count)].create_dataset(str(i), data=frame, dtype=dtype, compression="lzf")


def center_crop(image):
    h, w, c = image.shape
    new_h, new_w = h if h < w else w, w if w < h else h
    r_min, r_max = h//2 - new_h//2, h//2 + new_h//2
    c_min, c_max = w//2 - new_w//2, w//2 + new_w//2
    return image[r_min:r_max, c_min:c_max, :]


def read_video(video_file, image_size, grayscale=True):
    frames = []
    reader = imageio.get_reader(video_file)
    h, w = 240, 320
    new_h = image_size
    new_w = int(new_h / h * w)
    for img in reader:
        if grayscale:
            # Weighted sum of all three channels, not a channel pick:
            # Y = 0.299R + 0.587G + 0.114B (ITU-R 601-2). imageio yields RGB.
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        # Converting before the resize means one channel to interpolate instead
        # of three; for a linear filter the result is the same either way.
        pil_im = Image.fromarray(img)
        pil_im_rsz = pil_im.resize((new_w, new_h), Image.LANCZOS)
        frames.append(np.array(pil_im_rsz))   # (H, W) grayscale, (H, W, 3) colour
    return np.stack(frames)


def process_video(video_file, image_size, grayscale=True):
    frames = []
    try:
        frames = read_video(video_file, image_size, grayscale=grayscale)
    except StopIteration:
        pass
    except (KeyboardInterrupt, SystemExit):
        print("Ctrl+C!!")
        return "break"
    except:
        e = sys.exc_info()[0]
        print("ERROR:", e)
    return frames


def read_splits(splits_dir, split_idx, ucf_dir):
    # train
    txt_train = os.path.join(splits_dir, f"trainlist0{split_idx}.txt")
    vids_train = open(txt_train, 'r').read().splitlines()
    vids_train = [os.path.join(ucf_dir, line.split('.avi')[0] + '.avi') for line in vids_train]
    # test
    txt_test = os.path.join(splits_dir, f"testlist0{split_idx}.txt")
    vids_test = open(txt_test, 'r').read().splitlines()
    vids_test = [os.path.join(ucf_dir, line) for line in vids_test]
    # classes
    classes = {line.split(' ')[-1]: int(line.split(' ')[0])-1 for line in open(os.path.join(splits_dir, 'classInd.txt'), 'r').read().splitlines()}
    classes_train = [classes[os.path.basename(os.path.dirname(f))] for f in vids_train]
    classes_test = [classes[os.path.basename(os.path.dirname(f))] for f in vids_test]
    return vids_train, vids_test, classes_train, classes_test


def make_h5_from_ucf(ucf_dir, splits_dir, split_idx, image_size, out_dir='./h5_ds',
                     vids_per_shard=100000, force_h5=False, grayscale=True):

    # H5 maker
    h5_maker = UCF101_HDF5Maker(out_dir, num_per_shard=vids_per_shard, force=force_h5, video=True)

    vids_train, vids_test, classes_train, classes_test = read_splits(splits_dir, split_idx, ucf_dir)
    print("Train:", len(vids_train), "\nTest", len(vids_test))
    print("Storing frames as", "grayscale (H, W)" if grayscale else "RGB (H, W, 3)")

    h5_maker.writer.create_dataset('num_train', data=len(vids_train))
    h5_maker.writer.create_dataset('num_test', data=len(vids_test))
    videos = vids_train + vids_test
    classes = classes_train + classes_test

    for i in tqdm(range(len(videos))):
        frames = process_video(videos[i], image_size, grayscale=grayscale)
        if isinstance(frames, str) and frames == "break":
            break
        h5_maker.add_data((frames, classes[i]), dtype='uint8')

    h5_maker.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out_dir', type=str, help="Directory to save .hdf5 files")
    parser.add_argument('--ucf_dir', type=str, help="Path to UCF-101 videos")
    parser.add_argument('--splits_dir', type=str, help="Path to ucfTrainTestlist")
    parser.add_argument('--split_idx', type=int, choices=[1, 2, 3], default=3, help="Which split to use")
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--vids_per_shard', type=int, default=100000)
    parser.add_argument('--force_h5', type=eval, default=False)
    parser.add_argument('--color', action='store_true',
                        help="keep RGB frames (the original behaviour) instead of grayscale")

    args = parser.parse_args()

    make_h5_from_ucf(out_dir=args.out_dir, ucf_dir=args.ucf_dir, splits_dir=args.splits_dir,
                     split_idx=args.split_idx, image_size=args.image_size,
                     vids_per_shard=args.vids_per_shard, force_h5=args.force_h5,
                     grayscale=not args.color)
