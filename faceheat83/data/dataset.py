"""Keypoint records → (image, heatmap) training samples with synced augmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset

from faceheat83.config import HEATMAP_SIZE, INPUT_SIZE
from faceheat83.data.csv_format import KeypointRecord, resolve_image_path
from faceheat83.data.generator import generate_gaussian_heatmap
from faceheat83.schema import FLIP_INDICES, mirror_normalized_x


def seed_worker(worker_id: int) -> None:
  """DataLoader ``worker_init_fn``: give each worker its own augmentation RNG.

  Forked workers otherwise inherit an identical ``np.random.Generator`` state
  and draw the same augmentation sequence.
  """
  info = torch.utils.data.get_worker_info()
  if info is None:
    return
  if isinstance(info.dataset, KeypointHeatmapDataset):
    info.dataset.reseed(info.seed)


class KeypointHeatmapDataset(Dataset):
  """One ``KeypointRecord`` → ``(3, H, W)`` image tensor + ``(K, h, w)`` heatmaps.

  Images are stretch-resized to ``input_size`` (the same as inference), RGB in
  ``[0, 1]``. Augmentation (training only), applied with the keypoints moved
  exactly like the pixels:

  - brightness / contrast jitter ×[0.7, 1.3] (p = 0.8 each)
  - horizontal flip (p = 0.5) with left/right channels swapped via the schema
  - rotation ±12° about the image centre, black fill
  - scale ×[0.9, 1.1] about the image centre, black fill
  """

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
  ) -> None:
    self.records = records
    self.image_dir = Path(image_dir)
    self.sigma = float(sigma)
    self.input_size = input_size
    self.heatmap_size = heatmap_size
    self.augment = bool(augment)
    self.flip = bool(flip)
    self._rng = np.random.default_rng(seed)
    self._flip_map = np.asarray(FLIP_INDICES)

  def __len__(self) -> int:
    return len(self.records)

  def reseed(self, seed: int) -> None:
    """Replace the augmentation RNG (called once per DataLoader worker)."""
    self._rng = np.random.default_rng(seed % (2**32))

  def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
    record = self.records[index]
    image = Image.open(resolve_image_path(self.image_dir, record.image)).convert('RGB')
    image = image.resize(self.input_size, Image.Resampling.BILINEAR)
    points = record.points.copy()
    if self.augment:
      image, points = self._augment(image, points)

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
    return image_tensor, torch.from_numpy(heatmaps)

  def _augment(
    self,
    image: Image.Image,
    points: np.ndarray,
  ) -> tuple[Image.Image, np.ndarray]:
    """Photometric + geometric augmentation; keypoints move with the pixels."""
    width, height = image.size

    if self._rng.random() < 0.8:
      image = ImageEnhance.Brightness(image).enhance(float(self._rng.uniform(0.7, 1.3)))
    if self._rng.random() < 0.8:
      image = ImageEnhance.Contrast(image).enhance(float(self._rng.uniform(0.7, 1.3)))

    if self.flip and self._rng.random() < 0.5:
      image = ImageOps.mirror(image)
      flipped = np.empty_like(points)
      flipped[self._flip_map, 0] = mirror_normalized_x(points[:, 0], width)
      flipped[self._flip_map, 1] = points[:, 1]
      points = flipped

    angle = float(self._rng.uniform(-12.0, 12.0))
    if abs(angle) > 0.1:
      image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
      rad = np.deg2rad(-angle)
      cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
      # PIL rotates about (w/2, h/2) in edge coordinates = (w/2 - 0.5, h/2 - 0.5)
      # in the pixel-centre coordinates the labels use.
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
      # Exact map for the integer-rounded resize + integer paste offset, in
      # pixel-centre coordinates: p' = (p + 0.5) * new / old - 0.5 + offset.
      points[:, 0] = ((points[:, 0] * width + 0.5) * new_w / width - 0.5 + ox) / width
      points[:, 1] = ((points[:, 1] * height + 0.5) * new_h / height - 0.5 + oy) / height

    return image, points
