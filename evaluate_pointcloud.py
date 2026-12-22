from __future__ import absolute_import, division, print_function

import math
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import datasets
import networks
from layers import disp_to_depth
from losses_srg import backproject_to_3d
from options import SRGOptions
from utils import infer_decoder_flags, load_checkpoint, readlines

SPLITS_DIR = os.path.join(os.path.dirname(__file__), "splits")


def compute_unfiltered_pointcloud_metrics(depth, inv_K, patch_size=5, eps=1e-8):
    """Computes unfiltered 3D structural metrics on 100% of back-projected pixels.

    Metrics:
        - sv_cov: Local 3D covariance surface variation lambda_0 / (lambda_0 + lambda_1 + lambda_2).
        - npr:    Normal perturbation ratio sqrt(lambda_0 / (lambda_0 + lambda_1 + lambda_2)).
    """
    b, _, h, w = depth.shape
    pad = patch_size // 2
    k2 = patch_size * patch_size
    pts = backproject_to_3d(depth, inv_K)

    sv_cov_acc = 0.0
    npr_acc = 0.0
    for bi in range(b):
        pt_i = pts[bi : bi + 1]
        patches = F.unfold(
            F.pad(pt_i, (pad, pad, pad, pad), mode="replicate"), kernel_size=patch_size
        )
        patches = patches.view(3, k2, h * w).permute(2, 1, 0)
        centered = patches - patches.mean(dim=1, keepdim=True)
        cov = torch.matmul(centered.transpose(-2, -1), centered) / float(k2)
        eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)

        eig_sum = eigvals.sum(dim=-1).clamp(min=eps)
        sv_cov_i = eigvals[..., 0] / eig_sum
        npr_i = torch.sqrt(sv_cov_i.clamp(min=0.0))

        sv_cov_acc = sv_cov_acc + sv_cov_i.mean()
        npr_acc = npr_acc + npr_i.mean()

    return {
        "sv_cov": sv_cov_acc / float(b),
        "npr": npr_acc / float(b),
        "num_points": float(h * w),
    }


def compute_anv_metrics(depth, color, inv_K, edge_quantile=0.90):
    """Computes local angular normal variation (ANV, in degrees) split into interior vs boundary."""
    b = depth.shape[0]
    pts = backproject_to_3d(depth, inv_K)
    vx = pts[:, :, 1:-1, 2:] - pts[:, :, 1:-1, :-2]
    vy = pts[:, :, 2:, 1:-1] - pts[:, :, :-2, 1:-1]
    n = torch.cross(vy, vx, dim=1)
    n = n / torch.norm(n, p=2, dim=1, keepdim=True).clamp(min=1e-8)

    nc = n[:, :, 1:-1, 1:-1]
    nr = n[:, :, 1:-1, 2:]
    nl = n[:, :, 1:-1, :-2]
    nd = n[:, :, 2:, 1:-1]
    nu = n[:, :, :-2, 1:-1]

    def ang_deg(a, b_vec):
        c = (a * b_vec).sum(dim=1).abs().clamp(0.0, 1.0 - 1e-6)
        return torch.acos(c) * (180.0 / math.pi)

    anv_map = 0.25 * (ang_deg(nc, nr) + ang_deg(nc, nl) + ang_deg(nc, nd) + ang_deg(nc, nu))

    c_mid = color[:, :, 2:-2, 2:-2]
    gr = (color[:, :, 2:-2, 3:-1] - c_mid).abs().mean(dim=1)
    gl = (color[:, :, 2:-2, 1:-3] - c_mid).abs().mean(dim=1)
    gd = (color[:, :, 3:-1, 2:-2] - c_mid).abs().mean(dim=1)
    gu = (color[:, :, 1:-3, 2:-2] - c_mid).abs().mean(dim=1)
    rgb_grad = torch.maximum(torch.maximum(gr, gl), torch.maximum(gd, gu))

    anv_all, anv_int, anv_bnd = [], [], []
    for bi in range(b):
        am = anv_map[bi]
        rg = rgb_grad[bi]
        thresh = torch.quantile(rg.reshape(-1), edge_quantile)
        bnd_mask = rg >= thresh
        int_mask = ~bnd_mask
        anv_all.append(float(am.mean().cpu()))
        if int_mask.any():
            anv_int.append(float(am[int_mask].mean().cpu()))
        if bnd_mask.any():
            anv_bnd.append(float(am[bnd_mask].mean().cpu()))

    return {
        "anv": float(np.mean(anv_all)),
        "anv_int": float(np.mean(anv_int)) if anv_int else float("nan"),
        "anv_bnd": float(np.mean(anv_bnd)) if anv_bnd else float("nan"),
    }


def compute_pbr_metrics(depth, edge_ratio=1.35):
    """Computes unfiltered Point-Cloud Boundary Bleeding Ratio (PBR, %) and coverage (%)."""
    b = depth.shape[0]
    d_max = F.max_pool2d(depth, kernel_size=5, stride=1, padding=2)
    d_min = -F.max_pool2d(-depth, kernel_size=5, stride=1, padding=2)

    d_c = depth[:, :, 2:-2, 2:-2]
    d_max = d_max[:, :, 2:-2, 2:-2]
    d_min = d_min[:, :, 2:-2, 2:-2]

    pbr_vals, cov_vals = [], []
    for bi in range(b):
        dc = d_c[bi]
        dmx = d_max[bi]
        dmn = d_min[bi]
        valid = torch.isfinite(dc) & (dmn > 1e-4)
        cand = valid & ((dmx / dmn.clamp(min=1e-4)) > edge_ratio)
        n_tot = int(valid.sum().item())
        n_cand = int(cand.sum().item())
        cov_vals.append((n_cand / max(n_tot, 1)) * 100.0)
        if n_cand > 0:
            span = (dmx - dmn).clamp(min=1e-6)
            rel = (dc - dmn) / span
            bleed = cand & (rel > 0.25) & (rel < 0.75)
            pbr_vals.append(float(bleed.sum().item() / n_cand * 100.0))

    return {
        "pbr": float(np.mean(pbr_vals)) if pbr_vals else float("nan"),
        "pbr_cov": float(np.mean(cov_vals)) if cov_vals else 0.0,
    }


def compute_gt_fpr(gt, pred, valid_mask, k=7, min_valid=4, edge_ratio=1.35):
    """Computes Ground-Truth-Anchored Flying-Pixel Rate (GT-FPR, %) and GT-BDE."""
    gt_t = torch.from_numpy(gt).float().unsqueeze(0).unsqueeze(0)
    vm_t = torch.from_numpy(valid_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    pad = k // 2

    vcnt = F.avg_pool2d(vm_t, kernel_size=k, stride=1, padding=pad)[0, 0].numpy() * (k * k)
    gt_max = F.max_pool2d(
        torch.where(vm_t > 0.5, gt_t, torch.full_like(gt_t, -1e6)),
        kernel_size=k,
        stride=1,
        padding=pad,
    )[0, 0].numpy()
    gt_min = (
        -F.max_pool2d(
            -torch.where(vm_t > 0.5, gt_t, torch.full_like(gt_t, 1e6)),
            kernel_size=k,
            stride=1,
            padding=pad,
        )
    )[0, 0].numpy()

    ok = (vcnt >= min_valid) & valid_mask & (gt_min > 1e-3)
    span = np.clip(gt_max - gt_min, 1e-4, None)
    gt_rel = (gt - gt_min) / span
    is_fg = gt_rel <= 0.25
    is_bg = gt_rel >= 0.75
    edge_band = ok & ((gt_max / np.clip(gt_min, 1e-4, None)) > edge_ratio) & (is_fg | is_bg)
    n_px = int(edge_band.sum())
    if n_px < 10:
        return None

    pred_rel = (pred - gt_min) / span
    mid_air = (pred_rel > 0.25) & (pred_rel < 0.75)
    gt_fpr = float((mid_air & edge_band).sum() / n_px * 100.0)
    gt_bde = float(np.mean(np.abs(pred[edge_band] - gt[edge_band]) / gt[edge_band]))
    return {"gt_fpr": gt_fpr, "gt_bde": gt_bde, "n_px": n_px}


@torch.no_grad()
def evaluate_pointcloud(opt):
    assert opt.load_weights_folder is not None, "Specify --load_weights_folder"
    weights_dir = os.path.expanduser(opt.load_weights_folder)
    assert os.path.isdir(weights_dir), f"Cannot find folder at {weights_dir}"

    device = torch.device("cpu" if (opt.no_cuda or not torch.cuda.is_available()) else "cuda")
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
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=opt.num_workers)

    encoder = networks.LiteMono(model=opt.model, height=feed_height, width=feed_width)
    decoder = networks.DepthDecoder(
        encoder.num_ch_enc,
        scales=range(3),
        use_siru=use_siru,
        use_aniso=use_aniso,
        hard_infer=hard_infer,
    )
    encoder.load_state_dict(
        {k: v for k, v in encoder_dict.items() if k in encoder.state_dict()}, strict=True
    )
    decoder.load_state_dict(decoder_dict, strict=True)
    encoder.to(device).eval()
    decoder.to(device).eval()

    gt_path = os.path.join(SPLITS_DIR, opt.eval_split, "gt_depths.npz")
    gt_depths = (
        np.load(gt_path, fix_imports=True, encoding="latin1", allow_pickle=True)["data"]
        if os.path.isfile(gt_path)
        else None
    )

    sv_cov_list, npr_list = [], []
    anv_list, anv_int_list, anv_bnd_list = [], [], []
    pbr_list, cov_list = [], []
    gt_fpr_list, gt_bde_list = [], []
    pts_per_frame = feed_height * feed_width
    frame_cursor = 0

    for data in dataloader:
        color = data[("color", 0, 0)].to(device)
        inv_K = data[("inv_K", 0)].to(device)
        out = decoder(encoder(color), color)
        disp = out[("disp", 0)]
        scaled_disp, depth = disp_to_depth(disp, opt.min_depth, opt.max_depth)

        pc_m = compute_unfiltered_pointcloud_metrics(depth, inv_K)
        anv_m = compute_anv_metrics(depth, color, inv_K)
        pbr_m = compute_pbr_metrics(depth)

        sv_cov_list.append(float(pc_m["sv_cov"].cpu()))
        npr_list.append(float(pc_m["npr"].cpu()))
        anv_list.append(anv_m["anv"])
        if not math.isnan(anv_m["anv_int"]):
            anv_int_list.append(anv_m["anv_int"])
        if not math.isnan(anv_m["anv_bnd"]):
            anv_bnd_list.append(anv_m["anv_bnd"])
        if not math.isnan(pbr_m["pbr"]):
            pbr_list.append(pbr_m["pbr"])
        cov_list.append(pbr_m["pbr_cov"])

        if gt_depths is not None:
            sd_np = scaled_disp.cpu()[:, 0].numpy()
            for bi in range(sd_np.shape[0]):
                gt = gt_depths[frame_cursor]
                gh, gw = gt.shape[:2]
                mask = (gt > 1e-3) & (gt < 80.0)
                crop = np.array(
                    [0.40810811 * gh, 0.99189189 * gh, 0.03594771 * gw, 0.96405229 * gw]
                ).astype(np.int32)
                crop_mask = np.zeros_like(mask, dtype=bool)
                crop_mask[crop[0] : crop[1], crop[2] : crop[3]] = True
                mask = mask & crop_mask

                pred_disp_nn = cv2.resize(sd_np[bi], (gw, gh), interpolation=cv2.INTER_NEAREST)
                pred_d = 1.0 / np.clip(pred_disp_nn, 1e-6, None)
                pred_d = np.clip(pred_d * (np.median(gt[mask]) / np.median(pred_d[mask])), 1e-3, 80.0)
                st = compute_gt_fpr(gt, pred_d, mask, k=7, min_valid=4, edge_ratio=1.35)
                if st is not None:
                    gt_fpr_list.append(st["gt_fpr"])
                    gt_bde_list.append(st["gt_bde"])
                frame_cursor += 1
        else:
            frame_cursor += color.shape[0]

    print(
        f"Unfiltered 3D Point-Cloud Evaluation ({feed_width}x{feed_height}, "
        f"PCD={pts_per_frame} pts/frame, SIRU={use_siru}, Aniso={use_aniso}):"
    )
    print(f"  SV_cov  (down): {np.mean(sv_cov_list):.5f}")
    print(f"  NPR     (down): {np.mean(npr_list):.4f}")
    print(
        f"  ANV     (deg) : all={np.mean(anv_list):.3f}, "
        f"int={np.mean(anv_int_list):.3f}, bnd={np.mean(anv_bnd_list):.3f}"
    )
    print(f"  PBR     (down): {np.mean(pbr_list):.2f}% (cov={np.mean(cov_list):.2f}%)")
    if gt_fpr_list:
        print(
            f"  GT-FPR-NN (down): {np.mean(gt_fpr_list):.2f}%  |  GT-BDE: {np.mean(gt_bde_list):.4f}"
        )


if __name__ == "__main__":
    evaluate_pointcloud(SRGOptions().parse())
