import math
import torch
import torch.nn as nn
from mmengine.model import BaseModule


class ECA_1(BaseModule):

    def __init__(self, k_size=None, init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.k_size = k_size
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = None
        self.sigmoid = nn.Sigmoid()

    def _build(self, c: int):
        if self.k_size is None:
            t = int(abs((math.log2(c) + 1) / 2))
            k = t if t % 2 else t + 1
            k = max(3, k)
        else:
            k = int(self.k_size)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.conv is None:
            self._build(x.size(1))
            self.conv = self.conv.to(x.device)

        y = self.avg_pool(x)                  # [B,C,1,1]
        y = y.squeeze(-1).transpose(-1, -2)   # [B,1,C]
        y = self.conv(y)                      # [B,1,C]
        y = y.transpose(-1, -2).unsqueeze(-1) # [B,C,1,1]
        y = self.sigmoid(y)
        return x * y
