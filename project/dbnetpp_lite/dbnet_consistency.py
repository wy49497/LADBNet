from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F


# Flat LA-DBNet core package: DBNet is exposed by ladbnet_core.modeling.
from ladbnet_core.modeling import DBNet


class DBNetConsistency(DBNet):


    def __init__(
        self,
        consistency_weight: float = 0.10,
        consistency_mode: str = 'prob',
        consistency_loss: str = 'l1',
        detach_teacher: bool = True,

        # 退化增强
        aug_blur_prob: float = 0.6,
        aug_noise_prob: float = 0.1,
        aug_contrast_prob: float = 0.4,
        aug_specular_prob: float = 0.5,
        aug_jpeg_prob: float = 0.05,

        specular_strength: Tuple[float, float] = (0.25, 0.65),
        blur_sigma: Tuple[float, float] = (0.5, 1.8),
        noise_std: Tuple[float, float] = (0.0, 0.03),
        contrast_scale: Tuple[float, float] = (0.6, 1.5),
        jpeg_quality: Tuple[int, int] = (40, 90),

        # 文本区域加权 consistency
        consistency_mask_thr: float = 0.20,
        consistency_fg_weight: float = 3.0,
        consistency_bg_weight: float = 0.3,
        consistency_use_prob_sigmoid: bool = True,

        # warmup / ramp-up（按 iteration）
        consistency_warmup_iters: int = 2000,
        consistency_ramp_iters: int = 4000,

        img_mean: Tuple[float, float, float] = (123.675, 116.28, 103.53),
        img_std: Tuple[float, float, float] = (58.395, 57.12, 57.375),
        input_is_normalized: bool = True,

        eps: float = 1e-6,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.consistency_weight = float(consistency_weight)
        self.consistency_mode = consistency_mode
        self.consistency_loss = consistency_loss
        self.detach_teacher = bool(detach_teacher)

        self.aug_blur_prob = float(aug_blur_prob)
        self.aug_noise_prob = float(aug_noise_prob)
        self.aug_contrast_prob = float(aug_contrast_prob)
        self.aug_specular_prob = float(aug_specular_prob)
        self.aug_jpeg_prob = float(aug_jpeg_prob)

        self.specular_strength = specular_strength
        self.blur_sigma = blur_sigma
        self.noise_std = noise_std
        self.contrast_scale = contrast_scale
        self.jpeg_quality = jpeg_quality

        self.consistency_mask_thr = float(consistency_mask_thr)
        self.consistency_fg_weight = float(consistency_fg_weight)
        self.consistency_bg_weight = float(consistency_bg_weight)
        self.consistency_use_prob_sigmoid = bool(consistency_use_prob_sigmoid)

        self.consistency_warmup_iters = int(consistency_warmup_iters)
        self.consistency_ramp_iters = int(consistency_ramp_iters)

        self.register_buffer(
            'img_mean_tensor',
            torch.tensor(img_mean).view(1, 3, 1, 1),
            persistent=False
        )
        self.register_buffer(
            'img_std_tensor',
            torch.tensor(img_std).view(1, 3, 1, 1),
            persistent=False
        )
        self.input_is_normalized = bool(input_is_normalized)

        self.eps = float(eps)


        self.register_buffer(
            '_consistency_step',
            torch.zeros(1, dtype=torch.long),
            persistent=False
        )

    # ------------------------------------------------------------------
    # 基础退化函数
    # ------------------------------------------------------------------
    def _rand_prob(self, p: float, device: torch.device) -> bool:
        if p <= 0:
            return False
        if p >= 1:
            return True
        return bool(torch.rand(1, device=device).item() < p)

    def _apply_gaussian_blur(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        """简化版 Gaussian blur，避免依赖 kornia。
        用 depthwise conv + 动态高斯核实现。
        """
        if sigma <= 1e-6:
            return x

        radius = max(1, int(round(3 * sigma)))
        ksize = 2 * radius + 1
        device = x.device
        dtype = x.dtype

        coords = torch.arange(ksize, device=device, dtype=dtype) - radius
        g = torch.exp(-(coords ** 2) / (2 * sigma * sigma + self.eps))
        g = g / (g.sum() + self.eps)

        kernel2d = torch.outer(g, g)
        kernel2d = kernel2d.view(1, 1, ksize, ksize)

        c = x.shape[1]
        weight = kernel2d.repeat(c, 1, 1, 1)
        x = F.conv2d(x, weight, stride=1, padding=radius, groups=c)
        return x

    def _apply_noise(self, x: torch.Tensor, std: float) -> torch.Tensor:
        if std <= 1e-8:
            return x
        noise = torch.randn_like(x) * std
        return x + noise

    def _apply_contrast(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        """简单亮度/对比度扰动。"""
        mean = x.mean(dim=(2, 3), keepdim=True)
        return (x - mean) * scale + mean

    def _make_blob_mask(
        self,
        b: int,
        h: int,
        w: int,
        device: torch.device,
        strength: float,
    ) -> torch.Tensor:
        """生成局部高光/反光斑块 mask。"""
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=device),
            torch.linspace(-1, 1, w, device=device),
            indexing='ij'
        )

        masks = []
        for _ in range(b):
            cx = torch.empty(1, device=device).uniform_(-0.6, 0.6).item()
            cy = torch.empty(1, device=device).uniform_(-0.6, 0.6).item()
            sx = torch.empty(1, device=device).uniform_(0.08, 0.35).item()
            sy = torch.empty(1, device=device).uniform_(0.05, 0.25).item()

            blob = torch.exp(-(((xx - cx) ** 2) / (2 * sx * sx + self.eps) +
                               ((yy - cy) ** 2) / (2 * sy * sy + self.eps)))
            blob = blob.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
            masks.append(blob)

        mask = torch.cat(masks, dim=0)  # [B,1,H,W]
        mask = torch.clamp(mask * strength, 0, 1)
        return mask

    def _apply_specular(self, x: torch.Tensor, strength: float) -> torch.Tensor:

        b, c, h, w = x.shape
        mask = self._make_blob_mask(b, h, w, x.device, strength)
        out = x + mask * (1.0 - x)
        return torch.clamp(out, 0.0, 1.0)

    def _apply_fake_jpeg(self, x: torch.Tensor, quality: int) -> torch.Tensor:
        q = max(1, min(100, int(quality)))
        scale = 1.0
        if q < 80:
            scale = 0.75
        if q < 60:
            scale = 0.6
        if q < 45:
            scale = 0.5

        if scale >= 0.999:
            return x

        h, w = x.shape[-2:]
        nh = max(8, int(round(h * scale)))
        nw = max(8, int(round(w * scale)))
        y = F.interpolate(x, size=(nh, nw), mode='bilinear', align_corners=False)
        y = F.interpolate(y, size=(h, w), mode='bilinear', align_corners=False)
        return y

    def _denorm_to_01(self, x: torch.Tensor) -> torch.Tensor:
        """标准化空间 -> 近似 [0,1] 图像空间"""
        if not getattr(self, 'input_is_normalized', True):
            return torch.clamp(x, 0.0, 1.0)

        mean = self.img_mean_tensor.to(device=x.device, dtype=x.dtype) / 255.0
        std = self.img_std_tensor.to(device=x.device, dtype=x.dtype) / 255.0

        # x_norm = (x_img - mean) / std
        # => x_img = x_norm * std + mean
        x_img = x * std + mean
        return torch.clamp(x_img, 0.0, 1.0)

    def _norm_from_01(self, x: torch.Tensor) -> torch.Tensor:
        """[0,1] 图像空间 -> 标准化空间"""
        if not getattr(self, 'input_is_normalized', True):
            return torch.clamp(x, 0.0, 1.0)

        mean = self.img_mean_tensor.to(device=x.device, dtype=x.dtype) / 255.0
        std = self.img_std_tensor.to(device=x.device, dtype=x.dtype) / 255.0
        x_norm = (x - mean) / (std + self.eps)
        return x_norm

    def photometric_degrade(self, x: torch.Tensor) -> torch.Tensor:

        y = x.clone()
        device = y.device

        # ---- contrast：更建议在图像空间做，避免标准化空间下对比度含义偏移 ----
        if self._rand_prob(self.aug_contrast_prob, device):
            scale = torch.empty(1, device=device).uniform_(
                self.contrast_scale[0], self.contrast_scale[1]
            ).item()

            y_img = self._denorm_to_01(y)
            y_img = self._apply_contrast(y_img, scale)
            y_img = torch.clamp(y_img, 0.0, 1.0)
            y = self._norm_from_01(y_img)

        # ---- blur：可直接在当前张量空间做 ----
        if self._rand_prob(self.aug_blur_prob, device):
            sigma = torch.empty(1, device=device).uniform_(
                self.blur_sigma[0], self.blur_sigma[1]
            ).item()
            y = self._apply_gaussian_blur(y, sigma)

        # ---- noise：可直接在当前张量空间做 ----
        if self._rand_prob(self.aug_noise_prob, device):
            std = torch.empty(1, device=device).uniform_(
                self.noise_std[0], self.noise_std[1]
            ).item()
            y = self._apply_noise(y, std)

        # ---- specular：必须在 [0,1] 图像空间做更合理 ----
        if self._rand_prob(self.aug_specular_prob, device):
            strength = torch.empty(1, device=device).uniform_(
                self.specular_strength[0], self.specular_strength[1]
            ).item()

            y_img = self._denorm_to_01(y)
            y_img = self._apply_specular(y_img, strength)
            y = self._norm_from_01(y_img)

        # ---- fake jpeg：也更适合在 [0,1] 图像空间做 ----
        if self._rand_prob(self.aug_jpeg_prob, device):
            quality = int(torch.empty(1, device=device).uniform_(
                self.jpeg_quality[0], self.jpeg_quality[1]
            ).item())

            y_img = self._denorm_to_01(y)
            y_img = self._apply_fake_jpeg(y_img, quality)
            y_img = torch.clamp(y_img, 0.0, 1.0)
            y = self._norm_from_01(y_img)

        return y

    # ------------------------------------------------------------------
    # consistency 辅助函数
    # ------------------------------------------------------------------
    def _to_prob_map(self, x: torch.Tensor) -> torch.Tensor:
        """把 consistency target 尽量转为概率空间。"""
        if self.consistency_use_prob_sigmoid:
            # 如果值域明显不在 [0,1]，更像 logits，转 sigmoid 更稳
            if x.min().item() < 0.0 or x.max().item() > 1.0:
                x = torch.sigmoid(x)
        return x

    def _get_current_consistency_weight(self) -> float:
        """warmup + linear ramp-up 的当前 consistency 权重。"""
        step = int(self._consistency_step.item())
        base_w = float(self.consistency_weight)

        if step < self.consistency_warmup_iters:
            return 0.0

        ramp_pos = step - self.consistency_warmup_iters
        if self.consistency_ramp_iters <= 0:
            return base_w

        if ramp_pos >= self.consistency_ramp_iters:
            return base_w

        ratio = ramp_pos / float(self.consistency_ramp_iters)
        return base_w * ratio

    # ------------------------------------------------------------------
    # 预测结果抽取
    # ------------------------------------------------------------------
    def _extract_consistency_target(self, head_out) -> torch.Tensor:
        """从 det_head 输出中取出用于 consistency 的预测图。"""
        mode = self.consistency_mode.lower()

        # case 1: tensor
        if torch.is_tensor(head_out):
            return head_out

        # case 2: tuple/list
        if isinstance(head_out, (list, tuple)):
            for item in head_out:
                if torch.is_tensor(item):
                    return item

        # case 3: dict
        if isinstance(head_out, dict):
            pref = []
            if mode == 'prob':
                pref = [
                    'prob_logits', 'prob_map', 'prob_maps',
                    'shrink_logits', 'shrink_map', 'shrink_maps',
                    'binary_logits', 'binary_map', 'binary_maps',
                ]
            elif mode == 'binary':
                pref = [
                    'binary_logits', 'binary_map', 'binary_maps',
                    'prob_logits', 'prob_map', 'prob_maps',
                ]
            elif mode == 'thresh':
                pref = [
                    'thresh_logits', 'thresh_map', 'thresh_maps',
                    'prob_logits', 'prob_map', 'prob_maps',
                ]
            else:
                pref = [
                    'prob_logits', 'prob_map', 'prob_maps',
                    'binary_logits', 'binary_map', 'binary_maps',
                    'thresh_logits', 'thresh_map', 'thresh_maps',
                ]

            for k in pref:
                if k in head_out and torch.is_tensor(head_out[k]):
                    return head_out[k]

            for _, v in head_out.items():
                if torch.is_tensor(v):
                    return v

        raise RuntimeError(
            'Cannot extract consistency target from det_head output. '
            'Please inspect your local DBHead forward() return format.'
        )

    def _calc_consistency_loss(self, pred_clean: torch.Tensor, pred_aug: torch.Tensor) -> torch.Tensor:
        """文本区域加权 consistency loss。"""
        if self.detach_teacher:
            pred_clean = pred_clean.detach()

        clean_prob = self._to_prob_map(pred_clean)
        aug_prob = self._to_prob_map(pred_aug)

        # 用 clean 分支高响应区域生成 mask
        fg_mask = (clean_prob > self.consistency_mask_thr).float()

        # 文本区域高权重，背景区域保留弱约束
        weight = self.consistency_bg_weight + \
                 (self.consistency_fg_weight - self.consistency_bg_weight) * fg_mask

        if self.consistency_loss.lower() in ('l1', 'smoothl1'):
            diff = F.smooth_l1_loss(aug_prob, clean_prob, reduction='none')
        elif self.consistency_loss.lower() in ('mse', 'l2'):
            diff = F.mse_loss(aug_prob, clean_prob, reduction='none')
        else:
            raise ValueError(f'Unknown consistency_loss={self.consistency_loss}')

        loss = (diff * weight).sum() / (weight.sum() + self.eps)
        return loss

    def _loss_from_head_output(
        self,
        head_out,
        data_samples,
        feat_clean=None,
    ):

        if feat_clean is not None and hasattr(self.det_head, 'loss'):
            return self.det_head.loss(feat_clean, data_samples)

        raise RuntimeError(
            'Cannot compute supervision loss from det_head. '
            'Please inspect your local DBHead implementation.'
        )

    # ------------------------------------------------------------------
    # 核心：覆写 loss
    # ------------------------------------------------------------------
    def loss(self, inputs: torch.Tensor, data_samples: Sequence) -> Dict[str, torch.Tensor]:

        # step 自增
        self._consistency_step += 1

        # 1) clean 分支：只算一次 backbone+neck
        feat_clean = self.extract_feat(inputs)

        # 2) 原监督损失
        losses = self._loss_from_head_output(
            head_out=None,
            data_samples=data_samples,
            feat_clean=feat_clean,
        )

        # 3) clean 预测
        out_clean = self.det_head(feat_clean)

        # 4) 退化视图
        inputs_aug = self.photometric_degrade(inputs)

        # 5) aug 分支
        feat_aug = self.extract_feat(inputs_aug)
        out_aug = self.det_head(feat_aug)

        pred_clean = self._extract_consistency_target(out_clean)
        pred_aug = self._extract_consistency_target(out_aug)

        # 6) 当前 step 下的 consistency 权重
        cur_consistency_weight = self._get_current_consistency_weight()

        # 7) consistency loss
        loss_cons_raw = self._calc_consistency_loss(pred_clean, pred_aug)
        loss_cons = cur_consistency_weight * loss_cons_raw

        # 8) 写入日志
        losses['loss_consistency_raw'] = loss_cons_raw.detach()
        losses['loss_consistency_w'] = pred_clean.new_tensor(cur_consistency_weight)
        losses['loss_consistency'] = loss_cons

        return losses
