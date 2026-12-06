"""Stacked hourglass."""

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


class DepthMapHead(nn.Module):
  """Conv1×1 → ReLU → Conv1×1: depth map on the heatmap grid."""

  def __init__(self, filters: int) -> None:
    super().__init__()
    self.hidden = nn.Conv2d(filters, filters, 1)
    self.out = nn.Conv2d(filters, 1, 1)
    nn.init.zeros_(self.out.weight)
    nn.init.zeros_(self.out.bias)

  def forward(self, features: torch.Tensor) -> torch.Tensor:
    return self.out(F.relu(self.hidden(features)))


class StackedHourglass(nn.Module):

  def __init__(
    self,
    num_keypoints: int = NUM_KEYPOINTS,
    stacks: int = 2,
    filters: int = DEFAULT_FILTERS,
    stem_filters: int = 32,
    depth: int = 2,
    with_depth: bool = False,
  ) -> None:
    super().__init__()
    self.num_keypoints = int(num_keypoints)
    self.stacks = int(stacks)
    self.filters = int(filters)
    self.with_depth = bool(with_depth)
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
    self.depth_head = DepthMapHead(filters) if self.with_depth else None
    self._init_weights()
    if self.depth_head is not None:
      nn.init.zeros_(self.depth_head.out.weight)
      nn.init.zeros_(self.depth_head.out.bias)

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
  ) -> torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]:
    current = self.stem(x)
    outputs: list[torch.Tensor] = []
    features = current
    for stack in range(self.stacks):
      features = self.hourglasses[stack](current)
      heatmaps = self.heads[stack](features)
      outputs.append(heatmaps)
      if stack < self.stacks - 1:
        current = self.mergeFeatures[stack](features) + self.mergeHeatmaps[stack](heatmaps)
    heatmaps_out: torch.Tensor | list[torch.Tensor] = (
      outputs if return_all_stacks else outputs[-1]
    )
    if self.depth_head is None:
      return heatmaps_out
    depth_map = self.depth_head(features.detach())
    if return_all_stacks:
      return heatmaps_out, depth_map
    assert isinstance(heatmaps_out, torch.Tensor)
    return heatmaps_out, depth_map


def build_hourglass(
  num_keypoints: int = NUM_KEYPOINTS,
  stacks: int = 2,
  filters: int | None = None,
  with_depth: bool = False,
) -> nn.Module:
  if stacks < 1:
    raise ValueError(f'stacks must be >= 1, got {stacks}')
  width = DEFAULT_FILTERS if filters is None else int(filters)
  return StackedHourglass(
    num_keypoints=num_keypoints,
    stacks=stacks,
    filters=width,
    with_depth=with_depth,
  )
