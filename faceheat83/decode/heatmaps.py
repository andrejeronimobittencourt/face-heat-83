"""Sub-pixel heatmap decoding (DARK: Zhang et al., CVPR 2020).

Inverse of ``faceheat83.data.generator.generate_gaussian_heatmap``: a keypoint at
normalized ``x`` is encoded at heatmap coordinate ``x * (W - 1)``, so decoding
divides by ``W - 1``. Plain argmax would snap every point to the heatmap grid
(4 px at 224 input with 56×56 heatmaps).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from faceheat83.config import DecodeParams

LOG_FLOOR = 1e-10
MAX_OFFSET = 1.0
BLUR_TRUNCATE = 4.0


def modulate_heatmaps(heatmaps: np.ndarray, sigma: float) -> np.ndarray:
  """Smooth each ``(K, H, W)`` channel with the training Gaussian, keeping its peak height.

  Network outputs are not exact Gaussians; matching the target kernel makes the
  log-heatmap locally quadratic so the Taylor step is well posed.
  """
  planes = heatmaps.astype(np.float64)
  if sigma <= 0.0:
    return planes
  channels = planes.shape[0]
  peaks = planes.reshape(channels, -1).max(axis=1)
  blurred = gaussian_filter(planes, sigma=(0.0, sigma, sigma), truncate=BLUR_TRUNCATE)
  blurred_peaks = np.maximum(blurred.reshape(channels, -1).max(axis=1), LOG_FLOOR)
  return blurred * (np.maximum(peaks, 0.0) / blurred_peaks)[:, None, None]


def decode_heatmaps(
  heatmaps: np.ndarray,
  params: DecodeParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """Decode one sample's ``(K, H, W)`` heatmaps to normalized ``(K, 2)`` points.

  Integer argmax, then a second-order Taylor step on the log heatmap (exact for
  a Gaussian peak). Channels whose peak lies within the blur radius of the
  border skip the modulation, because any padding mode biases the blurred peak
  there; the 3×3 stencil is shifted inward for peaks on the border itself.

  Args:
    heatmaps: Network output (or target heatmaps) for one sample.
    params: Decode settings; ``params.sigma`` must match training.

  Returns:
    ``(points, confidences)``: points normalized as ``pixel / size`` (NaN where
    the peak is at or below ``params.min_peak``) and the raw peak height per
    channel clipped to ``[0, 1]`` (training targets peak at 1).
  """
  params = params or DecodeParams.inference()
  sigma = float(params.sigma)
  channels, height, width = heatmaps.shape
  if height < 3 or width < 3:
    raise ValueError(f'Heatmaps must be at least 3×3, got {height}×{width}')
  raw = heatmaps.reshape(channels, -1)
  flat = raw.argmax(axis=1)
  peak_y = flat // width
  peak_x = flat % width
  peak_values = raw.max(axis=1)

  radius = int(np.ceil(BLUR_TRUNCATE * sigma)) if sigma > 0.0 else 0
  near_border = (
    (peak_x < radius)
    | (peak_x > width - 1 - radius)
    | (peak_y < radius)
    | (peak_y > height - 1 - radius)
  )
  planes = np.where(
    near_border[:, None, None],
    heatmaps.astype(np.float64),
    modulate_heatmaps(heatmaps, sigma),
  )
  log_maps = np.log(np.maximum(planes, LOG_FLOOR))

  index = np.arange(channels)
  x = np.clip(peak_x, 1, width - 2)
  y = np.clip(peak_y, 1, height - 2)
  center = log_maps[index, y, x]
  dx = 0.5 * (log_maps[index, y, x + 1] - log_maps[index, y, x - 1])
  dy = 0.5 * (log_maps[index, y + 1, x] - log_maps[index, y - 1, x])
  dxx = log_maps[index, y, x + 1] - 2.0 * center + log_maps[index, y, x - 1]
  dyy = log_maps[index, y + 1, x] - 2.0 * center + log_maps[index, y - 1, x]
  dxy = 0.25 * (
    log_maps[index, y + 1, x + 1]
    - log_maps[index, y + 1, x - 1]
    - log_maps[index, y - 1, x + 1]
    + log_maps[index, y - 1, x - 1]
  )
  det = dxx * dyy - dxy**2
  # Only step where the Hessian is negative definite (a true local maximum).
  valid = (det > LOG_FLOOR) & (dxx < 0.0)
  safe_det = np.where(valid, det, 1.0)
  refined_x = x + np.where(valid, -(dyy * dx - dxy * dy) / safe_det, 0.0)
  refined_y = y + np.where(valid, -(dxx * dy - dxy * dx) / safe_det, 0.0)
  coords = np.stack(
    [
      np.where(valid, np.clip(refined_x, peak_x - MAX_OFFSET, peak_x + MAX_OFFSET), peak_x),
      np.where(valid, np.clip(refined_y, peak_y - MAX_OFFSET, peak_y + MAX_OFFSET), peak_y),
    ],
    axis=1,
  )

  points = (coords / np.array([width - 1, height - 1])).astype(np.float32)
  points[peak_values <= params.min_peak] = np.nan
  confidences = np.clip(peak_values, 0.0, 1.0).astype(np.float32)
  return points, confidences
