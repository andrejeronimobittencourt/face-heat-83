"""Training samples from keypoint records."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset

from faceheat83.config import HEATMAP_SIZE, INPUT_SIZE
from faceheat83.data.csv_format import KeypointRecord, depth_map_path, resolve_image_path
from faceheat83.data.generator import generate_gaussian_heatmap
from faceheat83.schema import FLIP_INDICES, mirror_normalized_x


def seed_worker(worker_id: int) -> None:
  info = torch.utils.data.get_worker_info()
  if info is None:
    return
  if isinstance(info.dataset, KeypointHeatmapDataset):
    info.dataset.reseed(info.seed)


class KeypointHeatmapDataset(Dataset):

  def __init__(
    self,
    records: list[KeypointRecord],
    image_dir: str | Path,
    sigma: float,
    input_size: tuple[int, int] = INPUT_SIZE,
    heatmap_size: tuple[int, int] = HEATMAP_SIZE,
    augment: bool = False,
    flip: bool = True,
    seed: int = 0,
    with_depth: bool = False,
    depth_maps_dir: str | Path | None = None,
  ) -> None:
    self.records = records
    self.image_dir = Path(image_dir)
    self.sigma = float(sigma)
    self.input_size = input_size
    self.heatmap_size = heatmap_size
    self.augment = bool(augment)
    self.flip = bool(flip)
    self.with_depth = bool(with_depth)
    self.depth_maps_dir = Path(depth_maps_dir) if depth_maps_dir is not None else None
    self._rng = np.random.default_rng(seed)
    self._flip_map = np.asarray(FLIP_INDICES)

  def __len__(self) -> int:
    return len(self.records)

  def reseed(self, seed: int) -> None:
    """Replace the augmentation RNG (called once per DataLoader worker)."""
    self._rng = np.random.default_rng(seed % (2**32))

  def __getitem__(
    self,
    index: int,
  ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    record = self.records[index]
    image = Image.open(resolve_image_path(self.image_dir, record.image)).convert('RGB')
    image = image.resize(self.input_size, Image.Resampling.BILINEAR)
    points = record.points.copy()
    depth_full = self._load_depth_full(record.image) if self.with_depth else None
    if self.augment:
      image, points, depth_full = self._augment(image, points, depth_full)

    image_array = np.asarray(image, dtype=np.float32) / 255.0
    heatmaps = np.zeros((points.shape[0], *self.heatmap_size), dtype=np.float32)
    for channel, (x, y) in enumerate(points):
      if np.isnan(x) or np.isnan(y) or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        continue
      heatmaps[channel] = generate_gaussian_heatmap(
        (float(x), float(y)),
        self.heatmap_size,
        self.sigma,
      )

    image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).contiguous()
    heatmap_tensor = torch.from_numpy(heatmaps)
    if not self.with_depth:
      return image_tensor, heatmap_tensor
    depth_target = self._depth_to_heatmap_grid(depth_full)
    return image_tensor, heatmap_tensor, torch.from_numpy(depth_target)

  def _load_depth_full(self, image_name: str) -> np.ndarray:
    if self.depth_maps_dir is None:
      raise RuntimeError('with_depth=True requires depth_maps_dir')
    map_path = depth_map_path(self.depth_maps_dir, image_name)
    if not map_path.is_file():
      raise FileNotFoundError(f'Missing depth map for {image_name}: {map_path}')
    depth_native = np.load(map_path).astype(np.float32)
    return cv2.resize(
      depth_native,
      self.input_size,
      interpolation=cv2.INTER_LINEAR,
    )

  def _depth_to_heatmap_grid(self, depth_full: np.ndarray | None) -> np.ndarray:
    height, width = self.heatmap_size
    if depth_full is None:
      return np.full((1, height, width), np.nan, dtype=np.float32)
    small = cv2.resize(
      depth_full.astype(np.float32),
      (width, height),
      interpolation=cv2.INTER_AREA,
    )
    return small[None, ...]

  def _augment(
    self,
    image: Image.Image,
    points: np.ndarray,
    depth_full: np.ndarray | None,
  ) -> tuple[Image.Image, np.ndarray, np.ndarray | None]:
    width, height = image.size
    if depth_full is not None:
      depth_full = depth_full.copy()
    empty_fill = float('nan')

    if self._rng.random() < 0.8:
      image = ImageEnhance.Brightness(image).enhance(float(self._rng.uniform(0.7, 1.3)))
    if self._rng.random() < 0.8:
      image = ImageEnhance.Contrast(image).enhance(float(self._rng.uniform(0.7, 1.3)))

    if self.flip and self._rng.random() < 0.5:
      image = ImageOps.mirror(image)
      if depth_full is not None:
        depth_full = np.fliplr(depth_full)
      flipped = np.empty_like(points)
      flipped[self._flip_map, 0] = mirror_normalized_x(points[:, 0], width)
      flipped[self._flip_map, 1] = points[:, 1]
      points = flipped

    angle = float(self._rng.uniform(-12.0, 12.0))
    if abs(angle) > 0.1:
      image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
      if depth_full is not None:
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
        depth_full = cv2.warpAffine(
          depth_full,
          matrix,
          (width, height),
          flags=cv2.INTER_LINEAR,
          borderMode=cv2.BORDER_CONSTANT,
          borderValue=empty_fill,
        )
      rad = np.deg2rad(-angle)
      cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
      cx, cy = width / 2.0 - 0.5, height / 2.0 - 0.5
      px = points[:, 0] * width - cx
      py = points[:, 1] * height - cy
      points[:, 0] = (cx + cos_a * px - sin_a * py) / width
      points[:, 1] = (cy + sin_a * px + cos_a * py) / height

    scale = float(self._rng.uniform(0.9, 1.1))
    if abs(scale - 1.0) > 0.01:
      new_w = max(1, int(round(width * scale)))
      new_h = max(1, int(round(height * scale)))
      scaled = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
      canvas = Image.new('RGB', (width, height), (0, 0, 0))
      ox = (width - new_w) // 2
      oy = (height - new_h) // 2
      canvas.paste(scaled, (ox, oy))
      image = canvas
      if depth_full is not None:
        scaled_depth = cv2.resize(
          depth_full, (new_w, new_h), interpolation=cv2.INTER_LINEAR,
        )
        depth_canvas = np.full((height, width), empty_fill, dtype=np.float32)
        y1 = max(0, oy)
        x1 = max(0, ox)
        y2 = min(height, oy + new_h)
        x2 = min(width, ox + new_w)
        src_y1 = y1 - oy
        src_x1 = x1 - ox
        depth_canvas[y1:y2, x1:x2] = scaled_depth[
          src_y1:src_y1 + (y2 - y1),
          src_x1:src_x1 + (x2 - x1),
        ]
        depth_full = depth_canvas
      points[:, 0] = ((points[:, 0] * width + 0.5) * new_w / width - 0.5 + ox) / width
      points[:, 1] = ((points[:, 1] * height + 0.5) * new_h / height - 0.5 + oy) / height

    return image, points, depth_full
