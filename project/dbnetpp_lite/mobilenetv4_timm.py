
from typing import Sequence, Tuple, List, Optional
from pathlib import Path
import warnings
import torch
import torch.nn as nn
from mmengine.model import BaseModule


class MobileNetV4Timm(BaseModule):


    def __init__(self,
                 model_name: str = 'mobilenetv4_conv_small',
                 out_indices: Tuple[int, ...] = (1, 2, 3, 4),
                 pretrained: bool = True,
                 checkpoint_path: str = '',
                 cache_dir: Optional[str] = None,
                 frozen_stages: int = -1,
                 norm_eval: bool = False,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.model_name = model_name
        self.out_indices = out_indices
        self.pretrained = pretrained
        self.checkpoint_path = checkpoint_path
        self.cache_dir = cache_dir
        self.frozen_stages = frozen_stages
        self.norm_eval = norm_eval

        try:
            import timm
        except Exception as e:
            raise ImportError(
                "MobileNetV4Timm requires timm. Please `pip install timm`."
            ) from e


        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            cache_dir=cache_dir,
            features_only=True,
            out_indices=out_indices
        )


        if checkpoint_path:
            self._load_local_checkpoint(self.backbone, checkpoint_path)

        try:
            self.out_channels: List[int] = list(self.backbone.feature_info.channels())
            print('backbone out_channels =', self.out_channels)
        except Exception:
            self.out_channels = None
            warnings.warn(
                "Cannot infer out_channels from timm feature_info; "
                "please set neck.in_channels manually in config."
            )

    def _load_local_checkpoint(self, model: nn.Module, checkpoint_path: str):
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

        # 读取 state_dict
        if ckpt_path.suffix.lower() == '.safetensors':
            try:
                from safetensors.torch import load_file
            except Exception as e:
                raise ImportError(
                    "Loading .safetensors requires `pip install safetensors`."
                ) from e
            state_dict = load_file(str(ckpt_path))
        else:
            ckpt = torch.load(str(ckpt_path), map_location='cpu')

            # 常见几种封装格式兼容
            if isinstance(ckpt, dict):
                for key in ['state_dict', 'model', 'model_ema', 'ema', 'net']:
                    if key in ckpt and isinstance(ckpt[key], dict):
                        ckpt = ckpt[key]
                        break

            if not isinstance(ckpt, dict):
                raise RuntimeError(f'Unsupported checkpoint format: {checkpoint_path}')

            state_dict = ckpt

        # 去掉可能的 module. 前缀
        new_state_dict = {}
        for k, v in state_dict.items():
            nk = k[7:] if k.startswith('module.') else k
            new_state_dict[nk] = v
        state_dict = new_state_dict

        # 只保留“当前 features_only 模型里存在，且 shape 一致”的参数
        model_state = model.state_dict()
        filtered_state = {}
        skipped = []

        for k, v in state_dict.items():
            if k in model_state and model_state[k].shape == v.shape:
                filtered_state[k] = v
            else:
                skipped.append(k)

        incompatible = model.load_state_dict(filtered_state, strict=False)

        print(f'[Local checkpoint] loaded params: {len(filtered_state)}')
        print(f'[Local checkpoint] skipped params: {len(skipped)}')
        if len(skipped) > 0:
            print('[Local checkpoint] example skipped keys:', skipped[:10])

        if hasattr(incompatible, 'missing_keys'):
            print('[Local checkpoint] missing keys:', len(incompatible.missing_keys))
        if hasattr(incompatible, 'unexpected_keys'):
            print('[Local checkpoint] unexpected keys:', len(incompatible.unexpected_keys))

    def train(self, mode: bool = True):
        super().train(mode)
        if self.norm_eval:
            for m in self.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                    m.eval()

        if self.frozen_stages >= 0:
            for name, param in self.backbone.named_parameters():
                if any(k in name for k in [
                    'conv_stem', 'bn1', 'blocks.0', 'blocks.1', 'stages.0', 'stages.1'
                ]):
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> Sequence[torch.Tensor]:
        return self.backbone(x)
