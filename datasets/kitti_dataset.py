from __future__ import absolute_import, division, print_function

import os
import numpy as np
import PIL.Image as pil
import skimage.transform

from kitti_utils import generate_depth_map
from .mono_dataset import MonoDataset

_FLIP_LEFT_RIGHT = getattr(pil, "Transpose", pil).FLIP_LEFT_RIGHT
_NEAREST = getattr(pil, "Resampling", pil).NEAREST


class KITTIDataset(MonoDataset):
    """Base dataset class for KITTI monocular depth estimation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.K = np.array(
            [
                [0.58, 0, 0.5, 0],
                [0, 1.92, 0.5, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        self.full_res_shape = (1242, 375)
        self.side_map = {"2": 2, "3": 3, "l": 2, "r": 3}

    def check_depth(self):
        line = self.filenames[0].split()
        scene_name = line[0]
        frame_index = int(line[1])
        velo_filename = os.path.join(
            self.data_path,
            scene_name,
            f"velodyne_points/data/{frame_index:010d}.bin",
        )
        return os.path.isfile(velo_filename)

    def get_color(self, folder, frame_index, side, do_flip):
        color = self.loader(self.get_image_path(folder, frame_index, side))
        if do_flip:
            color = color.transpose(_FLIP_LEFT_RIGHT)
        return color


class KITTIRAWDataset(KITTIDataset):
    """KITTI Raw dataset using Velodyne LiDAR scans for ground-truth depth."""

    def get_image_path(self, folder, frame_index, side):
        f_str = f"{frame_index:010d}{self.img_ext}"
        return os.path.join(
            self.data_path, folder, f"image_0{self.side_map[side]}/data", f_str
        )

    def get_depth(self, folder, frame_index, side, do_flip):
        calib_path = os.path.join(self.data_path, folder.split("/")[0])
        velo_filename = os.path.join(
            self.data_path,
            folder,
            f"velodyne_points/data/{int(frame_index):010d}.bin",
        )
        depth_gt = generate_depth_map(calib_path, velo_filename, self.side_map[side])
        depth_gt = skimage.transform.resize(
            depth_gt,
            self.full_res_shape[::-1],
            order=0,
            preserve_range=True,
            mode="constant",
        )
        if do_flip:
            depth_gt = np.fliplr(depth_gt)
        return depth_gt


class KITTIOdomDataset(KITTIDataset):
    """KITTI Odometry dataset loader."""

    def get_image_path(self, folder, frame_index, side):
        f_str = f"{frame_index:06d}{self.img_ext}"
        return os.path.join(
            self.data_path,
            f"sequences/{int(folder):02d}",
            f"image_{self.side_map[side]}",
            f_str,
        )


class KITTIDepthDataset(KITTIDataset):
    """KITTI dataset loader for improved dense ground-truth depth maps."""

    def get_image_path(self, folder, frame_index, side):
        f_str = f"{frame_index:010d}{self.img_ext}"
        return os.path.join(
            self.data_path, folder, f"image_0{self.side_map[side]}/data", f_str
        )

    def get_depth(self, folder, frame_index, side, do_flip):
        f_str = f"{frame_index:010d}.png"
        depth_path = os.path.join(
            self.data_path,
            folder,
            f"proj_depth/groundtruth/image_0{self.side_map[side]}",
            f_str,
        )
        depth_gt = pil.open(depth_path).resize(self.full_res_shape, _NEAREST)
        depth_gt = np.array(depth_gt).astype(np.float32) / 256.0
        if do_flip:
            depth_gt = np.fliplr(depth_gt)
        return depth_gt
