from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.cnn import ConvModule
from mmengine.model import BaseModule


class DepthwiseSeparableConv(BaseModule):


    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        norm_cfg: dict = dict(type='BN', requires_grad=True),
        act_cfg: dict = dict(type='ReLU'),
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.dw = ConvModule(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )
        self.pw = ConvModule(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


def _build_attention(attn_type: str, channels: int) -> nn.Module:

    t = (attn_type or 'none').lower()
    if t in ('none', 'identity', 'id'):
        return nn.Identity()

    if t == 'eca':
        # Your project-defined ECA
        from .light_attention import ECA_1
        return ECA_1()

    raise ValueError(
        f'Unknown attn_type={attn_type!r}. This clean package keeps only '
        'eca/none for dbnetpp_lite.'
    )


class DirectionalEnhance(BaseModule):


    def __init__(
        self,
        channels: int,
        norm_cfg: dict = dict(type='BN', requires_grad=True),
        act_cfg: dict = dict(type='ReLU'),
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)

        self.h_conv = ConvModule(
            channels,
            channels,
            kernel_size=(1, 5),
            stride=1,
            padding=(0, 2),
            groups=channels,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )
        self.v_conv = ConvModule(
            channels,
            channels,
            kernel_size=(5, 1),
            stride=1,
            padding=(2, 0),
            groups=channels,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )
        self.mix = ConvModule(
            channels * 2,
            channels,
            kernel_size=1,
            stride=1,
            padding=0,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.h_conv(x)
        v = self.v_conv(x)
        return self.mix(torch.cat([h, v], dim=1))



class DWConv3x3Enhance(BaseModule):


    def __init__(
        self,
        channels: int,
        norm_cfg: dict = dict(type='BN', requires_grad=True),
        act_cfg: dict = dict(type='ReLU'),
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.conv = ConvModule(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=channels,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def _build_deca_enhance(
    channels: int,
    enable: bool = True,
    conv_type: str = 'asym_dwconv_1x5_5x1',
    norm_cfg: dict = dict(type='BN', requires_grad=True),
    act_cfg: dict = dict(type='ReLU'),
) -> nn.Module:

    if not enable:
        return nn.Identity()

    t = (conv_type or 'asym_dwconv_1x5_5x1').lower()
    if t in ('asym_dwconv_1x5_5x1', 'asym', 'directional', 'dir'):
        return DirectionalEnhance(
            channels=channels,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )
    if t in ('dwconv3x3', '3x3', 'dw3x3'):
        return DWConv3x3Enhance(
            channels=channels,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )
    if t in ('identity', 'none', 'id'):
        return nn.Identity()

    raise ValueError(
        f'Unknown deca_directional_conv={conv_type!r}. '
        "Supported: 'asym_dwconv_1x5_5x1', 'dwconv3x3', 'identity'"
    )


class EdgeDirAwareAlign(BaseModule):


    def __init__(
        self,
        channels: int,
        norm_cfg: dict = dict(type='BN', requires_grad=True),
        act_cfg: dict = dict(type='ReLU'),
        deca_directional_enhance: bool = True,
        deca_directional_conv: str = 'asym_dwconv_1x5_5x1',
        deca_use_discrepancy_prompt: bool = True,
        deca_discrepancy_type: str = 'abs_diff',
        deca_gate_type: str = 'dual',
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)

        self.deca_directional_enhance = bool(deca_directional_enhance)
        self.deca_directional_conv = (deca_directional_conv or 'asym_dwconv_1x5_5x1').lower()
        self.deca_use_discrepancy_prompt = bool(deca_use_discrepancy_prompt)
        self.deca_discrepancy_type = (deca_discrepancy_type or 'abs_diff').lower()
        self.deca_gate_type = (deca_gate_type or 'dual').lower()

        if self.deca_discrepancy_type not in ('abs_diff', 'abs', 'absolute', 'cosine', 'cos'):
            raise ValueError(
                "deca_discrepancy_type must be one of "
                "['abs_diff', 'abs', 'absolute', 'cosine', 'cos']"
            )
        if self.deca_gate_type not in ('dual', 'single'):
            raise ValueError("deca_gate_type must be one of ['dual', 'single']")

        self.prev_dir = _build_deca_enhance(
            channels=channels,
            enable=self.deca_directional_enhance,
            conv_type=self.deca_directional_conv,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )
        self.up_dir = _build_deca_enhance(
            channels=channels,
            enable=self.deca_directional_enhance,
            conv_type=self.deca_directional_conv,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )

        # Full DECA 使用 [prev_d, up_d, discrepancy]；w/o discrepancy prompt 使用 [prev_d, up_d]
        edge_in_channels = channels * 3 if self.deca_use_discrepancy_prompt else channels * 2
        self.edge_proj = ConvModule(
            edge_in_channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )

        gate_out_channels = 2 if self.deca_gate_type == 'dual' else 1
        self.gate = nn.Sequential(
            ConvModule(
                channels * 3,  # [prev_d, up_d, edge_feat]
                channels,
                kernel_size=1,
                stride=1,
                padding=0,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
            ),
            nn.Conv2d(channels, gate_out_channels, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

        self.align = ConvModule(
            channels * 2,
            channels,
            kernel_size=1,
            stride=1,
            padding=0,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )

    def _calc_discrepancy(self, prev_d: torch.Tensor, up_d: torch.Tensor) -> torch.Tensor:
        """Calculate discrepancy prompt between two aligned features."""
        if self.deca_discrepancy_type in ('cosine', 'cos'):
            # cosine distance: [B,1,H,W] -> expand to [B,C,H,W] for channel-compatible concat
            cos_sim = F.cosine_similarity(prev_d, up_d, dim=1, eps=1e-6).unsqueeze(1)
            cos_dist = 1.0 - cos_sim
            return cos_dist.expand_as(prev_d)
        return torch.abs(prev_d - up_d)

    def forward(self, prev: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        prev_d = self.prev_dir(prev)
        up_d = self.up_dir(up)

        if self.deca_use_discrepancy_prompt:
            diff = self._calc_discrepancy(prev_d, up_d)
            edge_input = torch.cat([prev_d, up_d, diff], dim=1)
        else:
            edge_input = torch.cat([prev_d, up_d], dim=1)

        edge_feat = self.edge_proj(edge_input)

        gate = self.gate(torch.cat([prev_d, up_d, edge_feat], dim=1))
        if self.deca_gate_type == 'dual':
            g_prev = gate[:, 0:1, :, :]
            g_up = gate[:, 1:2, :, :]
        else:
            g_prev = gate
            g_up = gate

        # 残差式重标定，避免门控过强导致信息抑制
        prev_r = prev + prev * g_prev
        up_r = up + up * g_up

        fused = self.align(torch.cat([prev_r, up_r], dim=1))
        return fused


class LiteFPN(BaseModule):


    def __init__(
        self,
        in_channels: List[int],
        out_channels: int = 96,
        num_outs: int = 4,
        start_level: int = 0,
        end_level: int = -1,
        add_extra_convs: bool = False,
        attn_type: str = 'eca',
        attn_pos: str = 'out',
        attn_levels: str = 'all',
        align_levels: str = 'all',
        fuse_type: str = 'add',
        deca_directional_enhance: bool = True,
        deca_directional_conv: str = 'asym_dwconv_1x5_5x1',
        deca_use_discrepancy_prompt: bool = True,
        deca_discrepancy_type: str = 'abs_diff',
        deca_gate_type: str = 'dual',
        norm_cfg: dict = dict(type='BN', requires_grad=True),
        act_cfg: dict = dict(type='ReLU'),
        init_cfg=None,
        return_multi_level: bool = False,
    ):
        super().__init__(init_cfg=init_cfg)
        assert isinstance(in_channels, list)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.start_level = start_level
        self.end_level = end_level if end_level != -1 else self.num_ins
        self.add_extra_convs = add_extra_convs

        self.attn_type = attn_type
        self.attn_pos = (attn_pos or 'out').lower()
        self.attn_levels = (attn_levels or 'all').lower()
        self.align_levels = (align_levels or 'all').lower()
        self.fuse_type = (fuse_type or 'add').lower()
        self.deca_directional_enhance = bool(deca_directional_enhance)
        self.deca_directional_conv = (deca_directional_conv or 'asym_dwconv_1x5_5x1').lower()
        self.deca_use_discrepancy_prompt = bool(deca_use_discrepancy_prompt)
        self.deca_discrepancy_type = (deca_discrepancy_type or 'abs_diff').lower()
        self.deca_gate_type = (deca_gate_type or 'dual').lower()
        self.return_multi_level = return_multi_level

        if self.attn_pos not in ('out', 'lateral', 'fuse'):
            raise ValueError("attn_pos must be one of ['out','lateral','fuse']")
        if self.attn_levels not in ('all', 'p3_only'):
            raise ValueError("attn_levels must be one of ['all','p3_only']")
        if self.align_levels not in ('all', 'p3_only'):
            raise ValueError("align_levels must be one of ['all','p3_only']")
        if self.fuse_type not in ('add', 'concat'):
            raise ValueError("fuse_type must be one of ['add','concat'] in this clean package")

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        # attention modules per level
        self.attn = nn.ModuleList()

        # fusion helpers
        self.fuse_blocks = nn.ModuleList()  # AFF / iAFF
        self.fuse_align = nn.ModuleList()   # concat -> direction-edge aware align

        # build fusion modules
        num_levels = self.end_level - self.start_level
        num_fuse = max(0, num_levels - 1)

        if self.fuse_type == 'concat':
            for _ in range(num_fuse):
                self.fuse_align.append(
                    EdgeDirAwareAlign(
                        channels=out_channels,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg,
                        deca_directional_enhance=self.deca_directional_enhance,
                        deca_directional_conv=self.deca_directional_conv,
                        deca_use_discrepancy_prompt=self.deca_use_discrepancy_prompt,
                        deca_discrepancy_type=self.deca_discrepancy_type,
                        deca_gate_type=self.deca_gate_type,
                    )
                )

        # build per-level modules
        for i in range(self.start_level, self.end_level):
            self.lateral_convs.append(
                ConvModule(
                    in_channels[i],
                    out_channels,
                    kernel_size=1,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                )
            )

            self.fpn_convs.append(
                DepthwiseSeparableConv(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                )
            )

            # if attn_levels == p3_only -> only level 0 (highest resolution) has attention
            if self.attn_levels == 'p3_only' and (i != self.start_level):
                self.attn.append(nn.Identity())
            else:
                self.attn.append(_build_attention(attn_type, out_channels))

    def _maybe_attn(self, x: torch.Tensor, level_idx: int, where: str) -> torch.Tensor:
        if self.attn_pos == where:
            return self.attn[level_idx](x)
        return x

    def _use_align_on_level(self, level_idx: int) -> bool:

        if self.align_levels == 'all':
            return True
        if self.align_levels == 'p3_only':
            return level_idx == 0
        return True

    def forward(self, inputs: Sequence[torch.Tensor]):

        assert len(inputs) >= self.end_level
        feats = inputs[self.start_level:self.end_level]

        # lateral
        laterals: List[torch.Tensor] = []
        for i, l_conv in enumerate(self.lateral_convs):
            x = l_conv(feats[i])
            x = self._maybe_attn(x, i, where='lateral')
            laterals.append(x)

        # top-down fusion
        # laterals indices: 0..N-1 where 0 is highest-res
        for i in range(len(laterals) - 1, 0, -1):
            prev = laterals[i - 1]
            up = F.interpolate(laterals[i], size=prev.shape[-2:], mode='nearest')

            if self.fuse_type == 'add':
                fused = prev + up
            elif self.fuse_type == 'concat':
                if self._use_align_on_level(i - 1):
                    fused = self.fuse_align[i - 1](prev, up)
                else:
                    fused = prev + up
            else:
                fused = self.fuse_blocks[i - 1](prev, up)

            fused = self._maybe_attn(fused, i - 1, where='fuse')
            laterals[i - 1] = fused

        # outputs
        outs: List[torch.Tensor] = []
        for i, fpn_conv in enumerate(self.fpn_convs):
            y = fpn_conv(laterals[i])
            y = self._maybe_attn(y, i, where='out')
            outs.append(y)

        if self.num_outs > len(outs):
            for _ in range(self.num_outs - len(outs)):
                outs.append(F.max_pool2d(outs[-1], 1, stride=2))

        if self.return_multi_level:
            return outs
        return outs[0]
