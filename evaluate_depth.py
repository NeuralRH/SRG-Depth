from __future__ import absolute_import, division, print_function

import os
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

import datasets
import networks
from layers import disp_to_depth
from options import SRGOptions
from utils import infer_decoder_flags, load_checkpoint, readlines

try:
    from thop import clever_format, profile
except ImportError:
    clever_format = None
    profile = None

cv2.setNumThreads(0)
SPLITS_DIR = os.path.join(os.path.dirname(__file__), "splits")


def profile_once(encoder, decoder, x):
    """Profiles parameter count and FLOPs for a single input frame."""
    x_e = x[0:1]
    x_d = encoder(x_e)
    if profile is not None and clever_format is not None:
        flops_e, params_e = profile(encoder, inputs=(x_e,), verbose=False)
        flops_d, params_d = profile(decoder, inputs=(x_d, x_e), verbose=False)
        flops, params = clever_format([flops_e + flops_d, params_e + params_d], "%.3f")
        flops_e, params_e = clever_format([flops_e, params_e], "%.3f")
        flops_d, params_d = clever_format([flops_d, params_d], "%.3f")
    else:
        params_e_val = sum(p.numel() for p in encoder.parameters())
        params_d_val = sum(p.numel() for p in decoder.parameters())
        params = f"{(params_e_val + params_d_val) / 1e6:.3f}M"
        params_e = f"{params_e_val / 1e6:.3f}M"
        params_d = f"{params_d_val / 1e6:.3f}M"
        flops, flops_e, flops_d = "N/A", "N/A", "N/A"
    return flops, params, flops_e, params_e, flops_d, params_d


def compute_errors(gt, pred):
    """Computes standard 2D monocular depth metrics (AbsRel, SqRel, RMSE, RMSE_log, delta_1/2/3)."""
    thresh = np.maximum((gt / pred), (pred / gt))
    a1 = (thresh < 1.25).mean()
    a2 = (thresh < 1.25 ** 2).mean()
    a3 = (thresh < 1.25 ** 3).mean()

    rmse = np.sqrt(((gt - pred) ** 2).mean())
    rmse_log = np.sqrt(((np.log(gt) - np.log(pred)) ** 2).mean())
    abs_rel = np.mean(np.abs(gt - pred) / gt)
    sq_rel = np.mean(((gt - pred) ** 2) / gt)
    return abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3


def batch_post_process_disparity(l_disp, r_disp):
    """Applies Monodepth horizontal-flip post-processing."""
    _, h, w = l_disp.shape
    m_disp = 0.5 * (l_disp + r_disp)
    l, _ = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    l_mask = (1.0 - np.clip(20 * (l - 0.05), 0, 1))[None, ...]
    r_mask = l_mask[:, :, ::-1]
    return r_mask * l_disp + l_mask * r_disp + (1.0 - l_mask - r_mask) * m_disp


def evaluate(opt):
    """Evaluates 2D KITTI depth accuracy for a trained SRG-Depth checkpoint."""
    min_depth = 1e-3
    max_depth = 80.0
    device = torch.device("cpu" if (opt.no_cuda or not torch.cuda.is_available()) else "cuda")
    profile_stats = None

    if opt.ext_disp_to_eval is None:
        assert opt.load_weights_folder is not None, "Specify --load_weights_folder"
        weights_dir = os.path.expanduser(opt.load_weights_folder)
        assert os.path.isdir(weights_dir), f"Cannot find folder at {weights_dir}"
        print(f"-> Loading weights from {weights_dir} (device: {device})")

        filenames = readlines(os.path.join(SPLITS_DIR, opt.eval_split, "test_files.txt"))
        encoder_dict = load_checkpoint(os.path.join(weights_dir, "encoder.pth"), map_location=device)
        decoder_dict = load_checkpoint(os.path.join(weights_dir, "depth.pth"), map_location=device)

        feed_height = int(encoder_dict.get("height", opt.height))
        feed_width = int(encoder_dict.get("width", opt.width))

        opt_json_path = os.path.join(os.path.dirname(os.path.normpath(weights_dir)), "opt.json")
        use_siru, use_aniso, hard_infer = infer_decoder_flags(
            decoder_dict,
            opt_json_path=opt_json_path,
            use_siru=opt.use_siru,
            use_aniso=opt.use_aniso,
            disable_hard_infer=opt.disable_siru_hard_infer,
        )

        img_ext = ".png" if opt.png else ".jpg"
        dataset = datasets.KITTIRAWDataset(
            opt.data_path,
            filenames,
            feed_height,
            feed_width,
            [0],
            4,
            is_train=False,
            img_ext=img_ext,
        )
        dataloader = DataLoader(
            dataset,
            batch_size=16,
            shuffle=False,
            num_workers=opt.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )

        encoder = networks.LiteMono(model=opt.model, height=feed_height, width=feed_width)
        depth_decoder = networks.DepthDecoder(
            encoder.num_ch_enc,
            scales=range(3),
            use_siru=use_siru,
            use_aniso=use_aniso,
            hard_infer=hard_infer,
        )
        enc_weights = {k: v for k, v in encoder_dict.items() if k in encoder.state_dict()}
        encoder.load_state_dict(enc_weights, strict=True)
        depth_decoder.load_state_dict(decoder_dict, strict=True)

        encoder.to(device).eval()
        depth_decoder.to(device).eval()

        pred_disps = []
        print(
            f"-> Computing predictions at {feed_width}x{feed_height} "
            f"(SIRU={use_siru}, Aniso={use_aniso}, HardInfer={hard_infer})"
        )

        with torch.no_grad():
            for batch_idx, data in enumerate(dataloader):
                input_color = data[("color", 0, 0)].to(device)
                if batch_idx == 0:
                    profile_stats = profile_once(encoder, depth_decoder, input_color)

                if opt.post_process:
                    input_color = torch.cat((input_color, torch.flip(input_color, [3])), 0)

                output = depth_decoder(encoder(input_color), input_color)
                pred_disp, _ = disp_to_depth(output[("disp", 0)], opt.min_depth, opt.max_depth)
                pred_disp = pred_disp.cpu()[:, 0].numpy()

                if opt.post_process:
                    n = pred_disp.shape[0] // 2
                    pred_disp = batch_post_process_disparity(pred_disp[:n], pred_disp[n:, :, ::-1])

                pred_disps.append(pred_disp)

        pred_disps = np.concatenate(pred_disps)
    else:
        print(f"-> Loading predictions from {opt.ext_disp_to_eval}")
        pred_disps = np.load(opt.ext_disp_to_eval)

    if opt.save_pred_disps:
        out_dir = opt.load_weights_folder or "."
        output_path = os.path.join(out_dir, f"disps_{opt.eval_split}_split.npy")
        print(f"-> Saving predicted disparities to {output_path}")
        np.save(output_path, pred_disps)

    if opt.no_eval:
        print("-> Evaluation disabled. Done.")
        return

    gt_path = os.path.join(SPLITS_DIR, opt.eval_split, "gt_depths.npz")
    assert os.path.isfile(gt_path), (
        f"Ground-truth file not found at {gt_path}. Run export_gt_depth.py first."
    )
    gt_depths = np.load(gt_path, fix_imports=True, encoding="latin1", allow_pickle=True)["data"]

    print("-> Evaluating (mono median scaling)" if not opt.disable_median_scaling else "-> Evaluating")
    errors = []
    ratios = []

    for i in range(pred_disps.shape[0]):
        gt_depth = gt_depths[i]
        gt_height, gt_width = gt_depth.shape[:2]

        pred_disp = cv2.resize(pred_disps[i], (gt_width, gt_height))
        pred_depth = 1.0 / pred_disp

        if opt.eval_split == "eigen":
            mask = np.logical_and(gt_depth > min_depth, gt_depth < max_depth)
            crop = np.array(
                [
                    0.40810811 * gt_height,
                    0.99189189 * gt_height,
                    0.03594771 * gt_width,
                    0.96405229 * gt_width,
                ]
            ).astype(np.int32)
            crop_mask = np.zeros(mask.shape, dtype=bool)
            crop_mask[crop[0] : crop[1], crop[2] : crop[3]] = True
            mask = np.logical_and(mask, crop_mask)
        else:
            mask = gt_depth > 0

        pred_depth = pred_depth[mask] * opt.pred_depth_scale_factor
        gt_depth = gt_depth[mask]

        if not opt.disable_median_scaling:
            ratio = np.median(gt_depth) / np.median(pred_depth)
            ratios.append(ratio)
            pred_depth = pred_depth * ratio

        pred_depth = np.clip(pred_depth, min_depth, max_depth)
        errors.append(compute_errors(gt_depth, pred_depth))

    if not opt.disable_median_scaling and ratios:
        ratios = np.array(ratios)
        med = np.median(ratios)
        print(f"   Scaling ratios | med: {med:.3f} | std: {np.std(ratios / med):.3f}")

    mean_errors = np.array(errors).mean(0)
    print("\n  " + ("{:>8} | " * 7).format("abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"))
    print("  " + ("{:8.4f} | " * 7).format(*mean_errors.tolist()))
    if profile_stats is not None:
        flops, params, flops_e, params_e, flops_d, params_d = profile_stats
        print(
            f"\n  Profile: flops={flops}, params={params} "
            f"(encoder: {flops_e} / {params_e}, decoder: {flops_d} / {params_d})"
        )
    print("\n-> Done!")


if __name__ == "__main__":
    evaluate(SRGOptions().parse())
