# SRG-Depth

Official PyTorch implementation of **SRG-Depth: Sparse-Index Routing and Entropy-Decoupled 3D Geometric Regularization for Structurally Faithful Self-Supervised Monocular Depth Estimation**.

**Authors:** Ronghua Wu<sup>1</sup>, Yuanyao Lu<sup>1,*</sup>, Yanjie Zhong<sup>2</sup>, Chen Tao<sup>1</sup>  
<sup>1</sup> College of Control Science and Engineering, North China University of Technology, Beijing, China  
<sup>2</sup> School of Automation Science and Electrical Engineering, Beihang University, Beijing, China  
<sup>*</sup> Corresponding author: `luyy@ncut.edu.cn`

---

## Overview

Self-supervised monocular depth models often achieve competitive 2D pixel error metrics while still producing structurally corrupted 3D point clouds characterized by mid-air boundary *flying pixels* (caused by cross-edge bilinear upsampling) and undulating interior surfaces (due to lack of 3D tangent-plane constraints).

**SRG-Depth** resolves this boundary-vs-interior geometric conflict with only **+19K inference parameters** (`3.094M` total, `12.51` GFLOPs, `52.3 FPS` at `640x192` FP32 on RTX 2080 Ti) via three tightly coupled components:

1. **Sparse-Index Routing Upsampling (SIRU) + Anisotropic Directional Refinement** (`networks/srg_modules.py`): Replaces naive cross-edge bilinear upsampling at scales 0 and 1 with a bilinear-residual 3x3 candidate router guided by an `RGBEdgeStem`, discontinuity-adaptive temperature sharpening, and routing entropy minimization (`L_route`).
2. **Entropy-Decoupled 3D Surface Regularization (EDSR)** (`losses_srg.py`): Applies a stop-gradient 3D tangent-plane coplanarity loss (`L_EDSR`) strictly inside continuous surfaces gated jointly by RGB edge strength and SIRU's discontinuity indicator, avoiding fourth-order normal gradient amplification.
3. **Progressive Adaptive-Masked Cross-View Consistency (PMCC & Gated-Norm PMCC)** (`losses_srg.py`): Introduces late-stage cross-view inverse-depth consistency (`L_PMCC`) with exponential quantile scheduling, and a boundary-gated scale-normalized variant (`S3-Gated`) that suppresses depth-scale inflation while preserving boundary crispness.

![SRG-Depth Architecture](assets/architecture.png)

---

## Pretrained Checkpoints

All released checkpoints are located under [`checkpoints/`](checkpoints/) (`encoder.pth` + `depth.pth` only, ~11.9 MB per model; training-only PoseNet weights are excluded). Decoder flags (`use_siru`, `use_aniso`) are automatically detected from checkpoint keys during inference and evaluation.

| Checkpoint Folder | Paper Variant | AbsRel (↓) | RMSE (↓) | δ₁ (↑) | SV_cov (↓) | NPR (↓) | ANV_int (↓) | PBR (↓) | GT-FPR-NN (↓) | SHA-256 (`encoder` / `depth`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `checkpoints/srg_depth_full_kitti_640x192` | **S3 (Full, ep 19)** | 0.1087 | **4.6413** | 0.8846 | **0.00474** | **0.0448** | **5.062°** | 68.7% | 33.32% | `25e347735387` / `896bb47a62b7` |
| `checkpoints/srg_depth_gated_kitti_640x192` | **S3-Gated (ep 19)** | 0.1091 | 4.6893 | 0.8845 | 0.00491 | 0.0457 | 5.171° | **66.3%** | 32.18% | `64a3f7663e9a` / `88316783327d` |
| `checkpoints/srg_depth_stage2_kitti_640x192` | **S2 (Dual, ep 19)** | 0.1090 | 4.6575 | **0.8849** | 0.00600 | 0.0513 | 5.845° | 67.7% | **31.95%** | `6ddf171a09cd` / `8d9f70d1f0a7` |
| `checkpoints/srg_depth_full_ep13_kitti_640x192` | **S3 (Full, ep 13)** | **0.1075** | 4.6531 | 0.8841 | — | — | — | — | — | `b129e0b350e7` / `7ea98a3b1655` |

*Notes:* Controlled KITTI metrics above are measured at `640x192` without point filtering (`122,880` pts/frame).
- Choose **`srg_depth_full_kitti_640x192`** for the smoothest 3D interior geometry (`SV_cov`, `NPR`, `ANV_int`).
- Choose **`srg_depth_gated_kitti_640x192`** for the best overall balance of interior planarity, crisp boundaries (`PBR = 66.3%`), scale stability, and cross-domain transfer (`iBims-1 AbsRel = 0.3208`).
- Choose **`srg_depth_stage2_kitti_640x192`** for sharpest driving-scene boundary localization (`DrivingStereo AbsRel = 0.1577`, `GT-FPR-NN = 25.56%`).
- Choose **`srg_depth_full_ep13_kitti_640x192`** for peak 2D KITTI accuracy (`AbsRel = 0.1075`).

---

## Installation

```bash
conda create -n srg-depth python=3.10 -y
conda activate srg-depth
pip install -r requirements.txt
```

### Quick Smoke Test

Verify the full pipeline (forward/backward passes, all SRG losses, unfiltered 3D metrics, strict loading of all 4 checkpoints, and end-to-end `predict.py` CLI) without requiring the KITTI dataset or a GPU:

```bash
python test_smoke.py --no_cuda
```

Drop `--no_cuda` to run the smoke test on CUDA.

---

## Single-Image / Folder Inference

Run inference on a single image or a folder of images (auto-detects SIRU and Anisotropic Refinement from `depth.pth`):

```bash
python predict.py \
  --image_path path/to/image.png \
  --weights_folder checkpoints/srg_depth_full_kitti_640x192 \
  --output_dir outputs/demo \
  --save_npy \
  --save_ply
```

- Outputs `<name>_disp.png` (magma colormap), and optionally `<name>_disp.npy` (scaled disparity) and `<name>_pcd.ply` (unfiltered colored 3D point cloud).
- Add `--no_cuda` to run on CPU, or `--disable_siru_hard_infer` to use continuous soft SIRU routing.

---

## KITTI Evaluation (2D & Unfiltered 3D)

1. Download the [KITTI Raw](http://www.cvlibs.net/datasets/kitti/raw_data.php) dataset to `<KITTI_ROOT>`.
2. Export Eigen ground-truth Velodyne depth maps once:

```bash
python export_gt_depth.py --data_path <KITTI_ROOT> --split eigen
```

3. Run standard 2D KITTI depth evaluation:

```bash
python evaluate_depth.py \
  --data_path <KITTI_ROOT> \
  --png \
  --load_weights_folder checkpoints/srg_depth_full_kitti_640x192 \
  --eval_split eigen
```

4. Run unfiltered 3D structural point-cloud evaluation (`SV_cov`, `NPR`, `ANV_int`, `ANV_bnd`, `PBR`, `GT-FPR-NN`, `GT-BDE`):

```bash
python evaluate_pointcloud.py \
  --data_path <KITTI_ROOT> \
  --png \
  --load_weights_folder checkpoints/srg_depth_full_kitti_640x192 \
  --eval_split eigen
```

---

## Training

Download the ImageNet-pretrained Lite-Mono encoder checkpoint (`lite-mono-pretrain.pth`) from the official [Lite-Mono](https://github.com/noahzn/Lite-Mono) repository and specify its path via `--mypretrain`.

### SRG-Depth Full (S3)

```bash
python train.py \
  --data_path <KITTI_ROOT> \
  --png \
  --model_name srg_depth_full \
  --mypretrain path/to/lite-mono-pretrain.pth \
  --batch_size 12 \
  --num_epochs 20 \
  --lr 0.0001 5e-6 21 0.0001 1e-5 21 \
  --use_siru --use_aniso --route_ent_weight 0.005 \
  --use_edsr --surface_reg_weight 0.05 --edsr_start_epoch 1 \
  --use_pmcc --pmcc_weight 0.08 --pmcc_start_epoch 8 \
  --skip_train_gt_depth
```

### SRG-Depth Gated-Norm (S3-Gated)

Add `--pmcc_boundary_gated` to enable scale-normalized inverse-depth PMCC with nearest-neighbor sampling and SIRU jump exclusion:

```bash
python train.py \
  --data_path <KITTI_ROOT> \
  --png \
  --model_name srg_depth_gated \
  --mypretrain path/to/lite-mono-pretrain.pth \
  --batch_size 12 \
  --num_epochs 20 \
  --lr 0.0001 5e-6 21 0.0001 1e-5 21 \
  --use_siru --use_aniso --route_ent_weight 0.005 \
  --use_edsr --surface_reg_weight 0.05 --edsr_start_epoch 1 \
  --use_pmcc --pmcc_boundary_gated --pmcc_weight 0.08 --pmcc_start_epoch 8 \
  --skip_train_gt_depth
```

### SRG-Depth Stage 2 (S2 Dual, without PMCC)

Omit `--use_pmcc` from the command above to train the Stage-2 SIRU + Aniso + EDSR (Dual Gate) configuration.

---

## Repository Structure

```text
SRG-Depth/
├── assets/
│   └── architecture.png             # Model architecture overview
├── checkpoints/                     # Curated inference checkpoints (encoder.pth + depth.pth)
│   ├── srg_depth_full_kitti_640x192/
│   ├── srg_depth_gated_kitti_640x192/
│   ├── srg_depth_stage2_kitti_640x192/
│   └── srg_depth_full_ep13_kitti_640x192/
├── datasets/
│   ├── kitti_dataset.py             # KITTI Raw / Odom / Depth loaders
│   └── mono_dataset.py              # Base self-supervised monocular dataset
├── networks/
│   ├── depth_encoder.py             # Hybrid CNN-Transformer backbone
│   ├── depth_decoder.py             # Multi-scale decoder with SIRU & Anisotropic blocks
│   ├── srg_modules.py               # AnisotropicRefineBlock, RGBEdgeStem, SIRU
│   ├── pose_decoder.py              # Training-only PoseNet decoder
│   └── resnet_encoder.py            # Training-only ResNet encoder for PoseNet
├── splits/
│   ├── eigen/test_files.txt
│   └── eigen_zhou/{train,val}_files.txt
├── evaluate_depth.py                # 2D KITTI Eigen evaluation
├── evaluate_pointcloud.py           # Unfiltered 3D point-cloud evaluation
├── export_gt_depth.py               # KITTI Velodyne GT exporter
├── kitti_utils.py                   # Velodyne projection utilities
├── layers.py                        # Differentiable warping, SSIM, and geometry layers
├── losses_srg.py                    # L_route, L_EDSR, L_PMCC (baseline & gated-norm)
├── options.py                       # CLI configuration
├── predict.py                       # Single-image / folder inference (+ NPY / PLY export)
├── test_smoke.py                    # Self-contained end-to-end smoke test
├── train.py                         # Training entry point
├── trainer.py                       # Self-supervised training loop
├── utils.py                         # Checkpoint auto-detection and helpers
├── LICENSE
└── requirements.txt
```

---

## Citation

If you find this work useful for your research, please consider citing:

```bibtex
@misc{wu2026srgdepth,
  title  = {SRG-Depth: Sparse-Index Routing and Entropy-Decoupled 3D Geometric Regularization for Structurally Faithful Self-Supervised Monocular Depth Estimation},
  author = {Wu, Ronghua and Lu, Yuanyao and Zhong, Yanjie and Tao, Chen},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## Acknowledgments

This codebase builds upon the open-source implementations of [Lite-Mono](https://github.com/noahzn/Lite-Mono) and [Monodepth2](https://github.com/nianticlabs/monodepth2). We thank the authors for releasing their code and pretrained models.
