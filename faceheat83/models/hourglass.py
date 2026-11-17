"""Stacked hourglass: ``(B, 3, 224, 224)`` RGB → ``(B, K, 56, 56)`` heatmaps.

~0.59M parameters at 83 keypoints: 64-channel basic 3×3 residual blocks, 2 pooling
levels per stack, ``same`` padding, BatchNorm(eps 1e-3, momentum 0.01),
Glorot-uniform init.

Only the final stack's heatmaps are returned (and supervised);
``return_all_stacks=True`` exposes every stack for intermediate supervision.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from faceheat83.schema import NUM_KEYPOINTS

DEFAULT_FILTERS = 64
BN_MOMENTUM = 0.01
BN_EPS = 1e-3


def batch_norm(channels: int) -> nn.BatchNorm2d:
  """BatchNorm2d with this architecture's momentum / epsilon."""
  return nn.BatchNorm2d(channels, eps=BN_EPS, momentum=BN_MOMENTUM)


class Conv2dSame(nn.Conv2d):
  """Conv2d that keeps the spatial size for stride 1 (``same`` padding).

  For stride > 1 the extra row / column (when needed) goes on the bottom-right;
  symmetric padding would shift every feature map by half an input pixel.
  """

  def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1):
    super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=0, bias=True)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    padding: list[int] = []
    for size, kernel, stride in reversed(
      list(zip(x.shape[-2:], self.kernel_size, self.stride)),
    ):
      total = max((math.ceil(size / stride) - 1) * stride + kernel - size, 0)
      padding.extend([total // 2, total - total // 2])
    return super().forward(F.pad(x, padding))


class BasicResidual(nn.Module):
  """Conv3×3-BN-ReLU-Conv3×3-BN + identity, then ReLU."""

  def __init__(self, channels: int) -> None:
    super().__init__()
    self.conv1 = Conv2dSame(channels, channels, 3)
    self.bn1 = batch_norm(channels)
    self.conv2 = Conv2dSame(channels, channels, 3)
    self.bn2 = batch_norm(channels)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    out = F.relu(self.bn1(self.conv1(x)))
    return F.relu(self.bn2(self.conv2(out)) + x)


class HourglassModule(nn.Module):
  """Residual block, then ``depth`` × (max-pool, residual); nearest-upsample + skip."""

  def __init__(self, filters: int, depth: int) -> None:
    super().__init__()
    self.entry = BasicResidual(filters)
    self.down = nn.ModuleList([BasicResidual(filters) for _ in range(depth)])
    self.pool = nn.MaxPool2d(2)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    current = self.entry(x)
    skips = [current]
    for level, block in enumerate(self.down):
      current = block(self.pool(current))
      if level < len(self.down) - 1:
        skips.append(current)
    for skip in reversed(skips):
      current = F.interpolate(current, scale_factor=2, mode='nearest') + skip
    return current


class HeatmapHead(nn.Module):
  """Conv1×1 → ReLU → BN → Conv1×1 to one heatmap per keypoint."""

  def __init__(self, filters: int, num_keypoints: int) -> None:
    super().__init__()
    self.conv = Conv2dSame(filters, filters, 1)
    self.bn = batch_norm(filters)
    self.out = Conv2dSame(filters, num_keypoints, 1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.out(self.bn(F.relu(self.conv(x))))


class StackedHourglass(nn.Module):
  """Stacked hourglass landmark network.

  Stem: 7×7/2 conv (``stem_filters``) → residual → 3×3/2 conv (``filters``) →
  residual. Each stack: hourglass → heatmap head. Between stacks the next input
  is ``conv1×1(hourglass features) + conv1×1(heatmaps)``.
  """

  def __init__(
    self,
    num_keypoints: int = NUM_KEYPOINTS,
    stacks: int = 2,
    filters: int = DEFAULT_FILTERS,
    stem_filters: int = 32,
    depth: int = 2,
  ) -> None:
    super().__init__()
    self.num_keypoints = int(num_keypoints)
    self.stacks = int(stacks)
    self.filters = int(filters)
    self.stem = nn.Sequential(
      Conv2dSame(3, stem_filters, 7, stride=2),
      batch_norm(stem_filters),
      nn.ReLU(),
      BasicResidual(stem_filters),
      Conv2dSame(stem_filters, filters, 3, stride=2),
      batch_norm(filters),
      nn.ReLU(),
      BasicResidual(filters),
    )
    self.hourglasses = nn.ModuleList(
      [HourglassModule(filters, depth) for _ in range(stacks)],
    )
    self.heads = nn.ModuleList(
      [HeatmapHead(filters, num_keypoints) for _ in range(stacks)],
    )
    self.mergeFeatures = nn.ModuleList(
      [Conv2dSame(filters, filters, 1) for _ in range(stacks - 1)],
    )
    self.mergeHeatmaps = nn.ModuleList(
      [Conv2dSame(num_keypoints, filters, 1) for _ in range(stacks - 1)],
    )
    self._init_weights()

  def _init_weights(self) -> None:
    """Glorot-uniform kernels, zero biases."""
    for module in self.modules():
      if isinstance(module, nn.Conv2d):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)

  def forward(
    self,
    x: torch.Tensor,
    return_all_stacks: bool = False,
  ) -> torch.Tensor | list[torch.Tensor]:
    """``(B, 3, H, W)`` RGB in ``[0, 1]`` → ``(B, K, H/4, W/4)`` heatmaps."""
    current = self.stem(x)
    outputs: list[torch.Tensor] = []
    for stack in range(self.stacks):
      features = self.hourglasses[stack](current)
      heatmaps = self.heads[stack](features)
      outputs.append(heatmaps)
      if stack < self.stacks - 1:
        current = self.mergeFeatures[stack](features) + self.mergeHeatmaps[stack](heatmaps)
    return outputs if return_all_stacks else outputs[-1]


def build_hourglass(
  num_keypoints: int = NUM_KEYPOINTS,
  stacks: int = 2,
  filters: int | None = None,
) -> nn.Module:
  """Construct the stacked hourglass. ``filters=None`` uses ``DEFAULT_FILTERS``.

  Raises:
    ValueError: ``stacks < 1``.
  """
  if stacks < 1:
    raise ValueError(f'stacks must be >= 1, got {stacks}')
  width = DEFAULT_FILTERS if filters is None else int(filters)
  return StackedHourglass(num_keypoints=num_keypoints, stacks=stacks, filters=width)
