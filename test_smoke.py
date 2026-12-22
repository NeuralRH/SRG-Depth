from __future__ import absolute_import, division, print_function

import argparse
import os
import subprocess
import sys
import tempfile
import numpy as np
import PIL.Image as pil
import torch

import networks
from evaluate_pointcloud import (
    compute_anv_metrics,
    compute_gt_fpr,
    compute_pbr_metrics,
    compute_unfiltered_pointcloud_metrics,
)
from layers import disp_to_depth
from losses_srg import (
    compute_interior_normal_loss,
    compute_pmcc_loss,
    compute_routing_entropy_loss,
    compute_sc_sfm_loss,
    get_pmcc_schedule,
)
from utils import infer_decoder_flags, load_checkpoint

REPO_DIR = os.path.dirname(os.path.abspath(__file__))


def make_dummy_intrinsics(batch_size, height, width, device):
    K = np.array(
        [
            [0.58 * width, 0.0, 0.5 * width, 0.0],
            [0.0, 1.92 * height, 0.5 * height, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    inv_K = np.linalg.pinv(K).astype(np.float32)
    K_t = torch.from_numpy(K).unsqueeze(0).repeat(batch_size, 1, 1).to(device)
    inv_K_t = torch.from_numpy(inv_K).unsqueeze(0).repeat(batch_size, 1, 1).to(device)
    return K_t, inv_K_t


def test_forward_backward_and_losses(device):
    print("[1/4] Testing SRG-Depth forward/backward pass and all loss terms...")
    torch.manual_seed(0)
    b, h, w = 2, 192, 640
    x = torch.rand(b, 3, h, w, device=device)
    K, inv_K = make_dummy_intrinsics(b, h, w, device)

    encoder = networks.LiteMono(model="lite-mono", height=h, width=w).to(device)
    decoder = networks.DepthDecoder(
        encoder.num_ch_enc, scales=range(3), use_siru=True, use_aniso=True, hard_infer=True
    ).to(device)

    total_params = sum(p.numel() for p in encoder.parameters()) + sum(
        p.numel() for p in decoder.parameters()
    )
    print(f"      Inference parameter count: {total_params / 1e6:.3f}M")

    encoder.train()
    decoder.train()
    feats = encoder(x)
    out = decoder(feats, x)

    for s in (0, 1, 2):
        disp = out[("disp", s)]
        assert disp.shape == (b, 1, h // (2 ** s), w // (2 ** s)), f"Unexpected shape at scale {s}"
        assert torch.isfinite(disp).all(), f"Non-finite disparity at scale {s}"

    l_route = compute_routing_entropy_loss(out[("routing_entropy", 0)], out[("jump_indicator", 0)])
    _, depth_t = disp_to_depth(out[("disp", 0)], 0.1, 100.0)
    l_edsr = compute_interior_normal_loss(
        depth_t, x, inv_K, jump_indicator=out[("jump_indicator", 0)]
    )

    T = torch.eye(4, device=device).unsqueeze(0).repeat(b, 1, 1)
    T[:, 0, 3] = 0.05
    depth_s = (depth_t.detach() * 1.02).clamp(min=0.1)
    lam_g, q_val = get_pmcc_schedule(epoch=12, start_epoch=8, lambda_max=0.08)
    l_pmcc_base = compute_pmcc_loss(depth_t, depth_s, K, inv_K, T, q_ratio=q_val, boundary_gated=False)
    l_pmcc_gated = compute_pmcc_loss(
        depth_t,
        depth_s,
        K,
        inv_K,
        T,
        q_ratio=q_val,
        jump_indicator=out[("jump_indicator", 0)],
        boundary_gated=True,
    )
    l_sc, _ = compute_sc_sfm_loss(depth_t, depth_s, K, inv_K, T)

    total_loss = (
        0.005 * l_route + 0.05 * l_edsr + lam_g * (l_pmcc_base + l_pmcc_gated) + 0.01 * l_sc
    )
    assert torch.isfinite(total_loss), "Non-finite total loss"
    total_loss.backward()

    grad_count = sum(
        1
        for p in list(encoder.parameters()) + list(decoder.parameters())
        if p.grad is not None and torch.isfinite(p.grad).all()
    )
    assert grad_count > 0, "No gradients populated"
    print(
        f"      OK | L_route={l_route.item():.4f}, L_EDSR={l_edsr.item():.4f}, "
        f"L_PMCC={l_pmcc_base.item():.4f}, L_PMCC_gated={l_pmcc_gated.item():.4f}"
    )


def test_pointcloud_metrics(device):
    print("[2/4] Testing unfiltered 3D point-cloud metrics...")
    h, w = 96, 160
    _, inv_K = make_dummy_intrinsics(1, h, w, device)
    color = torch.rand(1, 3, h, w, device=device)

    # Synthetic scene with a sharp foreground/background depth cliff
    depth = torch.full((1, 1, h, w), 25.0, device=device)
    depth[:, :, 20:76, 40:120] = 8.0

    pc_m = compute_unfiltered_pointcloud_metrics(depth, inv_K)
    anv_m = compute_anv_metrics(depth, color, inv_K)
    pbr_m = compute_pbr_metrics(depth)

    gt_np = depth[0, 0].cpu().numpy()
    pred_np = gt_np.copy()
    gt_fpr = compute_gt_fpr(gt_np, pred_np, np.ones_like(gt_np, dtype=bool))
    assert gt_fpr is not None and gt_fpr["gt_fpr"] == 0.0, "Expected 0% GT-FPR for exact prediction"
    print(
        f"      OK | SV_cov={pc_m['sv_cov'].item():.5f}, NPR={pc_m['npr'].item():.4f}, "
        f"ANV_int={anv_m['anv_int']:.3f} deg, PBR={pbr_m['pbr']:.2f}%, GT-FPR={gt_fpr['gt_fpr']:.2f}%"
    )


def test_all_checkpoints(device):
    print("[3/4] Testing strict loading and inference on all released checkpoints...")
    ckpt_root = os.path.join(REPO_DIR, "checkpoints")
    assert os.path.isdir(ckpt_root), f"Missing checkpoints directory: {ckpt_root}"
    ckpt_dirs = sorted(
        d for d in os.listdir(ckpt_root) if os.path.isdir(os.path.join(ckpt_root, d))
    )
    assert len(ckpt_dirs) > 0, "No checkpoint directories found under checkpoints/"

    x = torch.rand(1, 3, 192, 640, device=device)
    for name in ckpt_dirs:
        cdir = os.path.join(ckpt_root, name)
        enc_sd = load_checkpoint(os.path.join(cdir, "encoder.pth"), map_location=device)
        dec_sd = load_checkpoint(os.path.join(cdir, "depth.pth"), map_location=device)
        use_siru, use_aniso, hard_infer = infer_decoder_flags(dec_sd)
        assert use_siru and use_aniso, f"Auto-detection failed for {name}"

        enc = networks.LiteMono(
            model="lite-mono", height=int(enc_sd["height"]), width=int(enc_sd["width"])
        )
        dec = networks.DepthDecoder(
            enc.num_ch_enc,
            scales=range(3),
            use_siru=use_siru,
            use_aniso=use_aniso,
            hard_infer=hard_infer,
        )
        enc.load_state_dict({k: v for k, v in enc_sd.items() if k in enc.state_dict()}, strict=True)
        dec.load_state_dict(dec_sd, strict=True)
        enc.to(device).eval()
        dec.to(device).eval()

        with torch.no_grad():
            out = dec(enc(x), x)
            disp = out[("disp", 0)]
            _, depth = disp_to_depth(disp, 0.1, 100.0)
        assert disp.shape == (1, 1, 192, 640)
        assert torch.isfinite(depth).all() and (depth > 0).all()
        print(
            f"      OK | {name:34s} | disp=[{disp.min().item():.4f}, {disp.max().item():.4f}] "
            f"| depth_med={depth.median().item():.2f} m"
        )


def test_predict_cli(no_cuda):
    print("[4/4] Testing predict.py CLI end-to-end (PNG + NPY + PLY export)...")
    ckpt_dir = os.path.join(REPO_DIR, "checkpoints", "srg_depth_full_kitti_640x192")
    with tempfile.TemporaryDirectory() as tmpdir:
        sample_img = os.path.join(tmpdir, "sample.png")
        arr = (np.random.RandomState(42).rand(375, 1242, 3) * 255).astype(np.uint8)
        pil.fromarray(arr).save(sample_img)

        out_dir = os.path.join(tmpdir, "out")
        cmd = [
            sys.executable,
            os.path.join(REPO_DIR, "predict.py"),
            "--image_path",
            sample_img,
            "--weights_folder",
            ckpt_dir,
            "--output_dir",
            out_dir,
            "--save_npy",
            "--save_ply",
        ]
        if no_cuda:
            cmd.append("--no_cuda")

        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        for fname in ("sample_disp.png", "sample_disp.npy", "sample_pcd.ply"):
            fpath = os.path.join(out_dir, fname)
            assert os.path.isfile(fpath) and os.path.getsize(fpath) > 0, f"Missing output: {fname}"
        print(f"      OK | predict.py generated PNG, NPY, and PLY outputs cleanly")


def main():
    parser = argparse.ArgumentParser(description="SRG-Depth smoke test suite")
    parser.add_argument("--no_cuda", action="store_true", help="run all smoke tests on CPU")
    args = parser.parse_args()

    device = torch.device("cpu" if (args.no_cuda or not torch.cuda.is_available()) else "cuda")
    print(f"Running SRG-Depth smoke tests on device: {device}")

    test_forward_backward_and_losses(device)
    test_pointcloud_metrics(device)
    test_all_checkpoints(device)
    test_predict_cli(no_cuda=(device.type == "cpu"))

    print("\nAll SRG-Depth smoke tests PASSED.")


if __name__ == "__main__":
    main()
