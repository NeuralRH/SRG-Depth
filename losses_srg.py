from __future__ import absolute_import, division, print_function

import math
import torch
import torch.nn.functional as F


def compute_routing_entropy_loss(routing_entropy, jump_indicator, eps=1e-6):
    """Penalizes ambiguous multi-neighbor blending across detected depth jumps."""
    weight = jump_indicator.detach()
    return (weight * routing_entropy).sum() / (weight.sum() + eps)


def backproject_to_3d(depth, inv_K):
    """Back-projects a dense depth map (B, 1, H, W) into 3D camera coordinates (B, 3, H, W)."""
    b, _, h, w = depth.shape
    device = depth.device
    dtype = depth.dtype

    xs = torch.arange(w, device=device, dtype=dtype)
    ys = torch.arange(h, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(grid_x)
    pix_coords = torch.stack([grid_x, grid_y, ones], dim=0).view(1, 3, h * w)
    pix_coords = pix_coords.expand(b, -1, -1)

    cam_points = torch.bmm(inv_K[:, :3, :3], pix_coords)
    cam_points = depth.view(b, 1, h * w) * cam_points
    return cam_points.view(b, 3, h, w)


def compute_interior_normal_loss(
    depth,
    img,
    inv_K,
    jump_indicator=None,
    edge_gamma=10.0,
    eps=1e-6,
):
    """Entropy-Decoupled 3D Surface Regularization (EDSR) loss.

    Computes stop-gradient 3D tangent-plane coplanarity residuals over continuous
    interior surfaces gated jointly by RGB edge strength and SIRU's discontinuity
    indicator, with inverse-quadratic distance balancing.
    """
    depth_norm = depth / depth.mean(dim=(2, 3), keepdim=True).clamp(min=1e-4)
    points_3d = backproject_to_3d(depth_norm, inv_K)

    with torch.no_grad():
        vx = points_3d[:, :, 1:-1, 2:] - points_3d[:, :, 1:-1, :-2]
        vy = points_3d[:, :, 2:, 1:-1] - points_3d[:, :, :-2, 1:-1]
        normals = torch.cross(vy, vx, dim=1)
        norm_mag = torch.norm(normals, p=2, dim=1, keepdim=True)
        valid_n = (norm_mag > 1e-8).float()
        normals = normals / norm_mag.clamp(min=1e-8)

    p_c = points_3d[:, :, 1:-1, 1:-1]
    d_scale = depth_norm[:, :, 1:-1, 1:-1].detach().clamp(min=0.05)

    res_r = torch.abs((normals * (points_3d[:, :, 1:-1, 2:] - p_c)).sum(dim=1, keepdim=True)) / d_scale
    res_l = torch.abs((normals * (points_3d[:, :, 1:-1, :-2] - p_c)).sum(dim=1, keepdim=True)) / d_scale
    res_d = torch.abs((normals * (points_3d[:, :, 2:, 1:-1] - p_c)).sum(dim=1, keepdim=True)) / d_scale
    res_u = torch.abs((normals * (points_3d[:, :, :-2, 1:-1] - p_c)).sum(dim=1, keepdim=True)) / d_scale
    plane_res = 0.25 * (res_r + res_l + res_d + res_u)

    img_c = img[:, :, 1:-1, 1:-1]
    g_r = torch.abs(img[:, :, 1:-1, 2:] - img_c).mean(dim=1, keepdim=True)
    g_l = torch.abs(img[:, :, 1:-1, :-2] - img_c).mean(dim=1, keepdim=True)
    g_d = torch.abs(img[:, :, 2:, 1:-1] - img_c).mean(dim=1, keepdim=True)
    g_u = torch.abs(img[:, :, :-2, 1:-1] - img_c).mean(dim=1, keepdim=True)
    img_grad = torch.maximum(torch.maximum(g_r, g_l), torch.maximum(g_d, g_u))
    rgb_gate = torch.exp(-edge_gamma * img_grad)

    if jump_indicator is not None:
        j = jump_indicator.detach()
        j_max = torch.maximum(
            j[:, :, 1:-1, 1:-1],
            torch.maximum(
                torch.maximum(j[:, :, 1:-1, 2:], j[:, :, 1:-1, :-2]),
                torch.maximum(j[:, :, 2:, 1:-1], j[:, :, :-2, 1:-1]),
            ),
        )
        int_gate = (1.0 - j_max).clamp(min=0.0)
    else:
        int_gate = 1.0

    dist_w = 1.0 / (d_scale ** 2 + 1.0)
    w = valid_n * rgb_gate * int_gate * dist_w
    return (w * plane_res).sum() / (w.sum() + eps)


def get_pmcc_schedule(
    epoch,
    start_epoch=8,
    lambda_max=0.08,
    q_min=0.40,
    q_max=0.85,
    k=0.25,
    r=0.25,
):
    """Returns progressive weight lambda_g(e) and adaptive quantile q(e) for PMCC."""
    if epoch < start_epoch:
        return 0.0, q_min
    dt = float(epoch - start_epoch + 1)
    lambda_g = lambda_max * (1.0 - math.exp(-k * dt))
    q_val = q_min + (q_max - q_min) * (1.0 - math.exp(-r * dt))
    return lambda_g, min(max(q_val, 0.05), 0.99)


def compute_pmcc_loss(
    depth_t,
    depth_s,
    K,
    inv_K,
    T_t2s,
    automask=None,
    q_ratio=0.80,
    eps=1e-7,
    jump_indicator=None,
    boundary_gated=False,
):
    """Progressive Adaptive-Masked Cross-View Consistency (PMCC) loss.

    When boundary_gated=False, computes baseline unnormalized inverse-depth PMCC
    with bilinear source sampling. When boundary_gated=True (Gated-Norm PMCC),
    switches to scale-normalized inverse-depth discrepancy, nearest-neighbor source
    sampling, and SIRU discontinuity exclusion (jump_indicator < 0.25).
    """
    b, _, h, w = depth_t.shape
    points_t = backproject_to_3d(depth_t, inv_K).view(b, 3, h * w)
    ones = torch.ones((b, 1, h * w), device=depth_t.device, dtype=depth_t.dtype)
    points_t_h = torch.cat([points_t, ones], dim=1)

    points_s = torch.bmm(T_t2s[:, :3, :], points_t_h)
    z_s = points_s[:, 2, :].view(b, 1, h, w)

    proj = torch.bmm(K[:, :3, :3], points_s)
    denom = proj[:, 2:3, :].clamp(min=eps)
    uv = (proj[:, :2, :] / denom).view(b, 2, h, w).permute(0, 2, 3, 1)

    u_norm = (uv[..., 0] / max(w - 1, 1) - 0.5) * 2.0
    v_norm = (uv[..., 1] / max(h - 1, 1) - 0.5) * 2.0
    grid = torch.stack([u_norm, v_norm], dim=-1)

    depth_s_sampled = F.grid_sample(
        depth_s,
        grid,
        mode="nearest" if boundary_gated else "bilinear",
        padding_mode="zeros",
        align_corners=True,
    )

    m_pos = (z_s > eps) & (depth_t > eps) & (depth_s_sampled > eps)
    m_fov = (u_norm.abs() <= 1.0) & (v_norm.abs() <= 1.0)
    m_valid = m_pos & m_fov.unsqueeze(1)

    if automask is not None:
        if automask.dim() == 3:
            automask = automask.unsqueeze(1)
        m_valid = m_valid & (automask > 0.5)

    if boundary_gated and jump_indicator is not None:
        m_valid = m_valid & (jump_indicator.detach() < 0.25)

    if not m_valid.any():
        return depth_t.sum() * 0.0

    inv_z_s = 1.0 / z_s.clamp(min=eps)
    inv_d_s = 1.0 / depth_s_sampled.clamp(min=eps)
    if boundary_gated:
        e_g = torch.abs(inv_z_s - inv_d_s) / (inv_z_s + inv_d_s + eps)
    else:
        e_g = torch.abs(inv_z_s - inv_d_s)

    valid_errors = e_g[m_valid].detach()
    if valid_errors.numel() > 1_000_000:
        stride = max(1, valid_errors.numel() // 500_000)
        valid_errors = valid_errors[::stride]

    mu = torch.quantile(valid_errors, q_ratio)
    geo_mask = m_valid & (e_g < mu)

    if not geo_mask.any():
        return depth_t.sum() * 0.0
    return e_g[geo_mask].mean()


def compute_sc_sfm_loss(depth_t, depth_s, K, inv_K, T_t2s, eps=1e-7):
    """SC-SfMLearner (Bian et al., NeurIPS 2019) geometry consistency loss baseline."""
    b, _, h, w = depth_t.shape
    points_t = backproject_to_3d(depth_t, inv_K).view(b, 3, h * w)
    ones = torch.ones((b, 1, h * w), device=depth_t.device, dtype=depth_t.dtype)
    points_t_h = torch.cat([points_t, ones], dim=1)

    points_s = torch.bmm(T_t2s[:, :3, :], points_t_h)
    z_s = points_s[:, 2, :].view(b, 1, h, w)

    proj = torch.bmm(K[:, :3, :3], points_s)
    uv = (proj[:, :2, :] / proj[:, 2:3, :].clamp(min=eps)).view(b, 2, h, w).permute(0, 2, 3, 1)

    u_norm = (uv[..., 0] / max(w - 1, 1) - 0.5) * 2.0
    v_norm = (uv[..., 1] / max(h - 1, 1) - 0.5) * 2.0
    grid = torch.stack([u_norm, v_norm], dim=-1)

    depth_s_sampled = F.grid_sample(
        depth_s, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )

    valid = (
        (z_s > eps)
        & (depth_s_sampled > eps)
        & (u_norm.abs() <= 1.0).unsqueeze(1)
        & (v_norm.abs() <= 1.0).unsqueeze(1)
    )
    d_diff = torch.abs(z_s - depth_s_sampled) / (z_s + depth_s_sampled + eps)
    if not valid.any():
        return depth_t.sum() * 0.0, torch.ones_like(depth_t)
    return d_diff[valid].mean(), (1.0 - d_diff.detach()).clamp(0.0, 1.0)
