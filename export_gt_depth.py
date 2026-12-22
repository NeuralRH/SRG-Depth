from __future__ import absolute_import, division, print_function

import argparse
import os
import numpy as np
import PIL.Image as pil

from kitti_utils import generate_depth_map
from utils import readlines


def export_gt_depths_kitti():
    parser = argparse.ArgumentParser(description="Export KITTI ground-truth depths")
    parser.add_argument(
        "--data_path", type=str, required=True, help="path to the root of the KITTI raw dataset"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="eigen",
        choices=["eigen", "eigen_benchmark"],
        help="evaluation split to export",
    )
    opt = parser.parse_args()

    split_folder = os.path.join(os.path.dirname(__file__), "splits", opt.split)
    lines = readlines(os.path.join(split_folder, "test_files.txt"))
    print(f"Exporting ground-truth depths for split '{opt.split}' ({len(lines)} frames)...")

    gt_depths = []
    for line in lines:
        folder, frame_id, _ = line.split()
        frame_id = int(frame_id)

        if opt.split == "eigen":
            calib_dir = os.path.join(opt.data_path, folder.split("/")[0])
            velo_filename = os.path.join(
                opt.data_path, folder, "velodyne_points/data", f"{frame_id:010d}.bin"
            )
            gt_depth = generate_depth_map(calib_dir, velo_filename, cam=2, vel_depth=True)
        else:
            gt_depth_path = os.path.join(
                opt.data_path, folder, "proj_depth", "groundtruth", "image_02", f"{frame_id:010d}.png"
            )
            gt_depth = np.array(pil.open(gt_depth_path)).astype(np.float32) / 256.0

        gt_depths.append(gt_depth.astype(np.float32))

    output_path = os.path.join(split_folder, "gt_depths.npz")
    np.savez_compressed(output_path, data=np.array(gt_depths, dtype=object))
    print(f"Saved ground-truth depths to {output_path}")


if __name__ == "__main__":
    export_gt_depths_kitti()
