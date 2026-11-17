"""Gaussian heatmap target generation."""

import numpy as np

from faceheat83.config import HEATMAP_SIZE


def generate_gaussian_heatmap(
  center: tuple[float, float],
  output_size: tuple[int, int] = HEATMAP_SIZE,
  sigma: float = 2.0,
) -> np.ndarray:
  """Peak-normalized 2D Gaussian for one keypoint.

  ``center`` is normalized (0-1) and encoded at heatmap coordinate
  ``center * (size - 1)``; ``faceheat83.decode.decode_heatmaps`` inverts this.
  """
  xs = np.linspace(0, output_size[1] - 1, output_size[1], dtype=np.float32)
  ys = np.linspace(0, output_size[0] - 1, output_size[0], dtype=np.float32)
  xx, yy = np.meshgrid(xs, ys)
  cx = center[0] * (output_size[1] - 1)
  cy = center[1] * (output_size[0] - 1)
  heatmap = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
  peak = float(np.max(heatmap))
  return heatmap / peak if peak > 0 else heatmap
