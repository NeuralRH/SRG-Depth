from __future__ import absolute_import, division, print_function

from collections import OrderedDict
import torch
import torch.nn as nn

try:
    from timm.layers import trunc_normal_
except ImportError:
    from timm.models.layers import trunc_normal_

from layers import Conv3x3, ConvBlock, upsample
from .srg_modules import (
    AnisotropicRefineBlock,
    RGBEdgeStem,
    SparseIndexRoutingUpsample,
)


class DepthDecoder(nn.Module):
    """Multi-scale depth decoder with optional Anisotropic Refinement and SIRU."""

    def __init__(
        self,
        num_ch_enc,
        scales=range(4),
        num_output_channels=1,
        use_skips=True,
        use_siru=False,
        use_aniso=False,
        siru_scales=(0, 1),
        hard_infer=True,
        guide_channels=16,
    ):
        super().__init__()

        self.num_output_channels = num_output_channels
        self.use_skips = use_skips
        self.upsample_mode = "bilinear"
        self.scales = scales
        self.use_siru = use_siru
        self.use_aniso = use_aniso
        self.siru_scales = tuple(siru_scales)

        self.num_ch_enc = num_ch_enc
        self.num_ch_dec = (self.num_ch_enc / 2).astype("int")

        self.convs = OrderedDict()
        for i in range(2, -1, -1):
            num_ch_in = self.num_ch_enc[-1] if i == 2 else self.num_ch_dec[i + 1]
            num_ch_out = self.num_ch_dec[i]
            self.convs[("upconv", i, 0)] = ConvBlock(num_ch_in, num_ch_out)

            num_ch_in = self.num_ch_dec[i]
            if self.use_skips and i > 0:
                num_ch_in += self.num_ch_enc[i - 1]
            num_ch_out = self.num_ch_dec[i]
            self.convs[("upconv", i, 1)] = ConvBlock(num_ch_in, num_ch_out)

        for s in self.scales:
            self.convs[("dispconv", s)] = Conv3x3(
                self.num_ch_dec[s], self.num_output_channels
            )

        self.decoder = nn.ModuleList(list(self.convs.values()))
        self.sigmoid = nn.Sigmoid()

        self.apply(self._init_weights)

        if self.use_aniso:
            self.aniso_blocks = nn.ModuleDict(
                {
                    str(s): AnisotropicRefineBlock(int(self.num_ch_dec[s]))
                    for s in self.scales
                    if s in (0, 1)
                }
            )

        if self.use_siru:
            self.rgb_stem = RGBEdgeStem(guide_channels=guide_channels)
            self.siru = nn.ModuleDict(
                {
                    str(s): SparseIndexRoutingUpsample(
                        dec_channels=int(self.num_ch_dec[s]),
                        guide_channels=guide_channels,
                        hard_infer=hard_infer,
                    )
                    for s in self.scales
                    if s in self.siru_scales
                }
            )

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, input_features, input_image=None):
        self.outputs = {}
        guides = (
            self.rgb_stem(input_image)
            if (self.use_siru and input_image is not None)
            else None
        )

        x = input_features[-1]
        for i in range(2, -1, -1):
            x = self.convs[("upconv", i, 0)](x)
            x = [upsample(x)]

            if self.use_skips and i > 0:
                x += [input_features[i - 1]]
            x = torch.cat(x, 1)
            x = self.convs[("upconv", i, 1)](x)

            if i in self.scales:
                feat_disp = (
                    self.aniso_blocks[str(i)](x)
                    if (self.use_aniso and str(i) in self.aniso_blocks)
                    else x
                )
                disp_logits = self.convs[("dispconv", i)](feat_disp)

                if guides is not None and str(i) in self.siru:
                    disp_coarse = self.sigmoid(disp_logits)
                    disp_fine, ent, jump = self.siru[str(i)](
                        disp_coarse, feat_disp, guides[i]
                    )
                    self.outputs[("disp", i)] = disp_fine
                    self.outputs[("routing_entropy", i)] = ent
                    self.outputs[("jump_indicator", i)] = jump
                else:
                    f = upsample(disp_logits, mode="bilinear")
                    self.outputs[("disp", i)] = self.sigmoid(f)

        return self.outputs
