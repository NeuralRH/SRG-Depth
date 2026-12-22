from __future__ import absolute_import, division, print_function

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AnisotropicRefineBlock(nn.Module):
    """Lightweight depthwise-separable anisotropic refinement block.

    Applies orthogonal 1D directional depthwise convolutions (1xK horizontal and
    Kx1 vertical) with a near-zero-initialized residual scale to strengthen
    surface continuity along roads, facades, and vertical structures.
    """

    def __init__(self, channels, kernel_size=5, init_scale=1e-4):
        super().__init__()
        pad = kernel_size // 2
        self.dw_h = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, kernel_size),
            padding=(0, pad),
            groups=channels,
            bias=False,
        )
        self.dw_v = nn.Conv2d(
            channels,
            channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            groups=channels,
            bias=False,
        )
        self.norm = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.gamma = nn.Parameter(init_scale * torch.ones(1, channels, 1, 1))

    def forward(self, x):
        feat = self.dw_h(x) + self.dw_v(x)
        feat = self.pw(self.act(self.norm(feat)))
        return x + self.gamma * feat


class RGBEdgeStem(nn.Module):
    """Lightweight high-resolution RGB guidance stem for boundary-aware routing.

    Extracts fine edge features at full resolution (scale 0) and half resolution
    (scale 1) so the disparity router can localize thin object silhouettes that
    are attenuated in deeper encoder stages.
    """

    def __init__(self, guide_channels=16):
        super().__init__()
        self.full_branch = nn.Sequential(
            nn.Conv2d(3, guide_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(guide_channels),
            nn.ELU(inplace=True),
            nn.Conv2d(guide_channels, guide_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(guide_channels),
            nn.ELU(inplace=True),
        )
        self.half_branch = nn.Sequential(
            nn.Conv2d(guide_channels, guide_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(guide_channels),
            nn.ELU(inplace=True),
        )

    def forward(self, image):
        """Returns guidance feature maps at scale 0 (H, W) and scale 1 (H/2, W/2)."""
        g0 = self.full_branch(image)
        g1 = self.half_branch(g0)
        return {0: g0, 1: g1}


class SparseIndexRoutingUpsample(nn.Module):
    """Sparse-Index Routing Upsampling (SIRU) for boundary-faithful 2x upsampling.

    Unfolds a 3x3 coarse disparity neighborhood and predicts residual routing logits
    over an exact bilinear log-prior, guided by high-resolution RGB cues, coarse
    decoder features, and subpixel parity coordinates. A discontinuity-adaptive
    temperature preserves smooth bilinear interpolation on continuous interiors
    while collapsing toward winner-take-one selection across sharp depth jumps.
    """

    def __init__(
        self,
        dec_channels,
        guide_channels=16,
        kernel_size=3,
        tau_smooth=1.0,
        tau_sharp=0.20,
        jump_beta=4.0,
        hard_infer=True,
        hard_infer_thresh=0.30,
    ):
        super().__init__()
        assert kernel_size == 3, "Bilinear-residual SIRU uses a 3x3 coarse neighborhood"
        self.kernel_size = kernel_size
        self.num_neighbors = kernel_size * kernel_size
        self.pad = kernel_size // 2
        self.tau_smooth = tau_smooth
        self.tau_sharp = tau_sharp
        self.jump_beta = jump_beta
        self.hard_infer = hard_infer
        self.hard_infer_thresh = hard_infer_thresh

        # Exact 2x bilinear weights mapped onto the 3x3 unfolded coarse grid (indices 0..8)
        bilin_table = torch.zeros(4, 9, dtype=torch.float32)
        bilin_table[0, [4, 3, 1, 0]] = torch.tensor([9.0, 3.0, 3.0, 1.0]) / 16.0
        bilin_table[1, [4, 5, 1, 2]] = torch.tensor([9.0, 3.0, 3.0, 1.0]) / 16.0
        bilin_table[2, [4, 3, 7, 6]] = torch.tensor([9.0, 3.0, 3.0, 1.0]) / 16.0
        bilin_table[3, [4, 5, 7, 8]] = torch.tensor([9.0, 3.0, 3.0, 1.0]) / 16.0
        self.register_buffer("bilin_log_prior", torch.log(bilin_table.clamp(min=1e-4)))

        self.dec_proj = nn.Sequential(
            nn.Conv2d(dec_channels, guide_channels, kernel_size=1, bias=False),
            nn.ELU(inplace=True),
        )
        in_ch = guide_channels * 2 + 2
        self.router = nn.Sequential(
            nn.Conv2d(in_ch, guide_channels, kernel_size=3, padding=1, bias=True),
            nn.ELU(inplace=True),
            nn.Conv2d(guide_channels, self.num_neighbors, kernel_size=1, bias=True),
        )
        self._init_router()

    def _init_router(self):
        last_conv = self.router[-1]
        nn.init.normal_(last_conv.weight, mean=0.0, std=1e-3)
        nn.init.constant_(last_conv.bias, 0.0)

    def _bilinear_prior_map(self, batch_size, height, width, device, dtype):
        """Constructs (B, 9, H, W) log-bilinear prior aligned to 2x2 subpixel phases."""
        y_idx = torch.arange(height, device=device) % 2
        x_idx = torch.arange(width, device=device) % 2
        phase_id = y_idx[:, None] * 2 + x_idx[None, :]
        prior = self.bilin_log_prior[phase_id].permute(2, 0, 1).unsqueeze(0)
        return prior.to(dtype=dtype).expand(batch_size, -1, -1, -1)

    @staticmethod
    def _subpixel_phase_grid(batch_size, height, width, device, dtype):
        """Creates 2-channel subpixel parity coordinates (-0.5 / +0.5) for 2x upsampling."""
        y_phase = (torch.arange(height, device=device, dtype=dtype) % 2) - 0.5
        x_phase = (torch.arange(width, device=device, dtype=dtype) % 2) - 0.5
        yy = y_phase.view(1, 1, height, 1).expand(batch_size, 1, height, width)
        xx = x_phase.view(1, 1, 1, width).expand(batch_size, 1, height, width)
        return torch.cat([yy, xx], dim=1)

    def forward(self, disp_coarse, dec_feat, guide_feat):
        """
        Args:
            disp_coarse: (B, 1, H_c, W_c) coarse disparity in (0, 1).
            dec_feat:    (B, C_dec, H_c, W_c) coarse decoder features.
            guide_feat:  (B, C_g, 2*H_c, 2*W_c) high-resolution RGB stem features.

        Returns:
            disp_fine:       (B, 1, 2*H_c, 2*W_c) upsampled disparity in (0, 1).
            routing_entropy: (B, 1, 2*H_c, 2*W_c) normalized routing entropy in [0, 1].
            jump_indicator:  (B, 1, 2*H_c, 2*W_c) soft discontinuity indicator in [0, 1).
        """
        b, _, h_c, w_c = disp_coarse.shape
        h_f, w_f = h_c * 2, w_c * 2

        # Extract 3x3 coarse disparity candidates aligned to the 2x fine grid
        padded = F.pad(disp_coarse, (self.pad, self.pad, self.pad, self.pad), mode="replicate")
        candidates = F.unfold(padded, kernel_size=self.kernel_size, stride=1)
        candidates = candidates.view(b, self.num_neighbors, h_c, w_c)
        candidates = candidates.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)

        # Compute relative disparity jump and adaptive temperature
        cand_max = candidates.max(dim=1, keepdim=True)[0]
        cand_min = candidates.min(dim=1, keepdim=True)[0]
        cand_mean = candidates.mean(dim=1, keepdim=True).clamp(min=1e-4)
        rel_jump = (cand_max - cand_min) / cand_mean
        excess_jump = F.relu(rel_jump.detach() - 0.15)
        jump_indicator = 1.0 - torch.exp(-self.jump_beta * excess_jump)

        tau = self.tau_sharp + (self.tau_smooth - self.tau_sharp) * torch.exp(
            -self.jump_beta * excess_jump
        )

        # Predict residual routing logits added to the bilinear log-prior
        ctx = self.dec_proj(dec_feat)
        ctx_up = F.interpolate(ctx, size=(h_f, w_f), mode="nearest")
        phase = self._subpixel_phase_grid(b, h_f, w_f, disp_coarse.device, disp_coarse.dtype)
        router_in = torch.cat([ctx_up, guide_feat, phase], dim=1)
        prior_logits = self._bilinear_prior_map(b, h_f, w_f, disp_coarse.device, disp_coarse.dtype)
        logits = prior_logits + self.router(router_in)

        weights = F.softmax(logits / tau, dim=1)

        # Normalized Shannon entropy in [0, 1]
        entropy = -(weights * torch.log(weights.clamp(min=1e-8))).sum(dim=1, keepdim=True)
        routing_entropy = entropy / math.log(self.num_neighbors)

        # Optional winner-take-one snapping on sharp jumps at inference
        if (not self.training) and self.hard_infer:
            hard_mask = (rel_jump > self.hard_infer_thresh).float()
            hard_idx = logits.argmax(dim=1, keepdim=True)
            hard_weights = torch.zeros_like(weights).scatter_(1, hard_idx, 1.0)
            weights_out = hard_mask * hard_weights + (1.0 - hard_mask) * weights
        else:
            weights_out = weights

        disp_fine = (weights_out * candidates).sum(dim=1, keepdim=True)
        return disp_fine, routing_entropy, jump_indicator
