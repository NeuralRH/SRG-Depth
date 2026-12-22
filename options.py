from __future__ import absolute_import, division, print_function

import argparse
import os

file_dir = os.path.dirname(__file__)


class SRGOptions:
    """Command-line configuration for SRG-Depth training and evaluation."""

    def __init__(self):
        self.parser = argparse.ArgumentParser(description="SRG-Depth options")

        # Paths
        self.parser.add_argument(
            "--data_path",
            type=str,
            help="path to the KITTI raw dataset root",
            default=os.path.join(file_dir, "kitti_data"),
        )
        self.parser.add_argument(
            "--log_dir",
            type=str,
            help="directory for checkpoints and TensorBoard logs",
            default="./runs",
        )

        # Training options
        self.parser.add_argument(
            "--model_name",
            type=str,
            help="experiment subfolder name under log_dir",
            default="srg_depth",
        )
        self.parser.add_argument(
            "--split",
            type=str,
            help="training split",
            choices=["eigen_zhou"],
            default="eigen_zhou",
        )
        self.parser.add_argument(
            "--model",
            type=str,
            help="encoder backbone variant",
            choices=["lite-mono", "lite-mono-small", "lite-mono-tiny", "lite-mono-8m"],
            default="lite-mono",
        )
        self.parser.add_argument("--weight_decay", type=float, default=1e-2, help="AdamW weight decay")
        self.parser.add_argument("--drop_path", type=float, default=0.2, help="stochastic depth rate")
        self.parser.add_argument(
            "--num_layers",
            type=int,
            default=18,
            choices=[18, 34, 50, 101, 152],
            help="ResNet depth for PoseNet encoder",
        )
        self.parser.add_argument(
            "--dataset",
            type=str,
            default="kitti",
            choices=["kitti", "kitti_odom", "kitti_depth"],
            help="dataset loader",
        )
        self.parser.add_argument(
            "--png",
            action="store_true",
            help="load raw KITTI .png images instead of .jpg",
        )
        self.parser.add_argument("--height", type=int, default=192, help="input image height")
        self.parser.add_argument("--width", type=int, default=640, help="input image width")
        self.parser.add_argument(
            "--disparity_smoothness",
            type=float,
            default=1e-3,
            help="edge-aware disparity smoothness weight",
        )
        self.parser.add_argument(
            "--scales",
            nargs="+",
            type=int,
            default=[0, 1, 2],
            help="decoder output scales used in the loss",
        )
        self.parser.add_argument("--min_depth", type=float, default=0.1, help="minimum depth")
        self.parser.add_argument("--max_depth", type=float, default=100.0, help="maximum depth")
        self.parser.add_argument("--use_stereo", action="store_true", help="include stereo pairs")
        self.parser.add_argument(
            "--frame_ids",
            nargs="+",
            type=int,
            default=[0, -1, 1],
            help="temporal frame offsets for monocular training",
        )
        self.parser.add_argument("--seed", type=int, default=42, help="random seed")

        # Optimization options
        self.parser.add_argument("--batch_size", type=int, default=12, help="minibatch size")
        self.parser.add_argument(
            "--lr",
            nargs="+",
            type=float,
            default=[0.0001, 5e-6, 21, 0.0001, 1e-5, 21],
            help="DepthNet and PoseNet scheduler params: [lr_d, min_lr_d, T0_d, lr_p, min_lr_p, T0_p]",
        )
        self.parser.add_argument("--num_epochs", type=int, default=20, help="number of training epochs")

        # Photometric / architecture ablations
        self.parser.add_argument("--v1_multiscale", action="store_true", help="use v1 multiscale loss")
        self.parser.add_argument("--avg_reprojection", action="store_true", help="average reprojection loss")
        self.parser.add_argument("--disable_automasking", action="store_true", help="disable auto-masking")
        self.parser.add_argument("--predictive_mask", action="store_true", help="use predictive mask")
        self.parser.add_argument("--no_ssim", action="store_true", help="disable SSIM term")
        self.parser.add_argument("--mypretrain", type=str, default=None, help="path to pretrained encoder")
        self.parser.add_argument(
            "--weights_init",
            type=str,
            default="pretrained",
            choices=["pretrained", "scratch"],
            help="PoseNet ResNet initialization",
        )
        self.parser.add_argument(
            "--pose_model_input",
            type=str,
            default="pairs",
            choices=["pairs", "all"],
            help="number of images fed to PoseNet",
        )
        self.parser.add_argument(
            "--pose_model_type",
            type=str,
            default="separate_resnet",
            choices=["separate_resnet", "shared"],
            help="PoseNet architecture",
        )

        # System options
        self.parser.add_argument("--no_cuda", action="store_true", help="disable CUDA and run on CPU")
        self.parser.add_argument("--num_workers", type=int, default=4, help="dataloader worker count")

        # Checkpoint loading
        self.parser.add_argument("--load_weights_folder", type=str, default=None, help="checkpoint folder")
        self.parser.add_argument(
            "--models_to_load",
            nargs="+",
            type=str,
            default=["encoder", "depth", "pose_encoder", "pose"],
            help="submodels to restore from load_weights_folder",
        )

        # Logging options
        self.parser.add_argument("--log_frequency", type=int, default=500, help="steps between logs")
        self.parser.add_argument("--save_frequency", type=int, default=1, help="epochs between saves")

        # Evaluation options
        self.parser.add_argument(
            "--disable_median_scaling", action="store_true", help="disable median depth scaling"
        )
        self.parser.add_argument(
            "--pred_depth_scale_factor", type=float, default=1.0, help="constant depth scale multiplier"
        )
        self.parser.add_argument(
            "--ext_disp_to_eval", type=str, default=None, help="optional .npy disparity file to evaluate"
        )
        self.parser.add_argument(
            "--eval_split",
            type=str,
            default="eigen",
            choices=["eigen"],
            help="evaluation split",
        )
        self.parser.add_argument(
            "--save_pred_disps", action="store_true", help="save predicted disparities as .npy"
        )
        self.parser.add_argument("--no_eval", action="store_true", help="skip GT metric calculation")
        self.parser.add_argument(
            "--post_process", action="store_true", help="apply horizontal-flip post-processing"
        )

        # SRG-Depth modules (SIRU + Aniso + EDSR + PMCC)
        self.parser.add_argument(
            "--use_siru",
            action="store_true",
            help="enable Sparse-Index Routing Upsampling (SIRU) in DepthDecoder",
        )
        self.parser.add_argument(
            "--disable_siru_hard_infer",
            action="store_true",
            help="disable winner-take-one snapping on sharp jumps at inference",
        )
        self.parser.add_argument(
            "--route_ent_weight",
            type=float,
            default=0.005,
            help="weight for SIRU boundary routing entropy loss L_route",
        )
        self.parser.add_argument(
            "--use_aniso",
            action="store_true",
            help="enable lightweight anisotropic directional refinement blocks",
        )
        self.parser.add_argument(
            "--use_edsr",
            action="store_true",
            help="enable Entropy-Decoupled 3D Surface Regularization (EDSR)",
        )
        self.parser.add_argument(
            "--surface_reg_weight",
            type=float,
            default=0.05,
            help="weight for EDSR interior 3D tangent-plane loss L_EDSR",
        )
        self.parser.add_argument(
            "--edsr_start_epoch",
            type=int,
            default=1,
            help="epoch at which EDSR activation begins",
        )
        self.parser.add_argument(
            "--edsr_rgb_only",
            action="store_true",
            help="ablation: disable SIRU jump gate in EDSR (RGB gate only)",
        )
        self.parser.add_argument(
            "--use_pmcc",
            action="store_true",
            help="enable Progressive Adaptive-Masked Cross-View Consistency (PMCC)",
        )
        self.parser.add_argument(
            "--pmcc_boundary_gated",
            action="store_true",
            help="enable Gated-Norm PMCC (scale-normalized inverse depth, nearest sampling, SIRU jump exclusion)",
        )
        self.parser.add_argument(
            "--pmcc_start_epoch",
            type=int,
            default=8,
            help="epoch at which PMCC activation begins",
        )
        self.parser.add_argument(
            "--pmcc_weight",
            type=float,
            default=0.08,
            help="maximum asymptotic weight lambda_max for PMCC",
        )
        self.parser.add_argument(
            "--pmcc_q_min", type=float, default=0.40, help="initial quantile ratio for PMCC"
        )
        self.parser.add_argument(
            "--pmcc_q_max", type=float, default=0.85, help="final quantile ratio for PMCC"
        )
        self.parser.add_argument(
            "--skip_train_gt_depth",
            action="store_true",
            help="skip loading Velodyne depth_gt during training for faster I/O",
        )
        self.parser.add_argument(
            "--sc_sfm_baseline",
            action="store_true",
            help="enable SC-SfMLearner geometry consistency baseline loss L_GC",
        )
        self.parser.add_argument(
            "--sc_sfm_weight", type=float, default=0.5, help="weight for SC-SfMLearner loss L_GC"
        )
        self.parser.add_argument(
            "--sc_sfm_start_epoch", type=int, default=0, help="start epoch for SC-SfMLearner L_GC"
        )

    def parse(self):
        self.options = self.parser.parse_args()
        return self.options


LiteMonoOptions = SRGOptions
