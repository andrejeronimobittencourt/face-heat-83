"""Heatmap decoding: blob isolation and soft-argmax."""

import numpy as np
from scipy.ndimage import gaussian_filter, label

from faceheat78.config import DecodeParams


def isolate_peak_blob(hm: np.ndarray, threshold_ratio: float) -> np.ndarray:
  """Keep only the connected activation blob containing the argmax peak."""
  hm = hm.astype(np.float32)
  height, width = hm.shape
  flat_index = int(np.argmax(hm))
  y_peak, x_peak = divmod(flat_index, width)
  peak_val = hm[y_peak, x_peak]
  if peak_val <= 0:
    return hm

  mask = hm >= (peak_val * threshold_ratio)
  labeled, _ = label(mask)
  peak_label = labeled[y_peak, x_peak]
  if peak_label == 0:
    cleaned = np.zeros_like(hm)
    cleaned[y_peak, x_peak] = peak_val
    return cleaned

  return np.where(labeled == peak_label, hm, 0.0).astype(np.float32)


def soft_argmax_2d(hm: np.ndarray, params: DecodeParams) -> np.ndarray:
  """Soft-argmax on one heatmap; returns normalized (x, y)."""
  height, width = hm.shape
  flat_index = int(np.argmax(hm))
  y_max, x_max = divmod(flat_index, width)
  half_win = params.window_size // 2

  y_min = max(0, y_max - half_win)
  y_max_lim = min(height, y_max + half_win + 1)
  x_min = max(0, x_max - half_win)
  x_max_lim = min(width, x_max + half_win + 1)

  local_hm = hm[y_min:y_max_lim, x_min:x_max_lim]
  if params.gaussian_local:
    local_hm = gaussian_filter(local_hm.astype(np.float32), sigma=1.0)

  hm_stable = hm - np.max(hm)
  local_hm_stable = local_hm - np.max(local_hm)

  exp_hm = np.exp(params.beta * hm_stable)
  exp_local = np.exp(params.beta * local_hm_stable)

  full_mass = np.sum(exp_hm)
  local_mass = np.sum(exp_local)
  mass_ratio = local_mass / (full_mass + 1e-8)
  use_local = mass_ratio >= params.mass_threshold

  if use_local:
    grid_y, grid_x = np.meshgrid(
      np.arange(y_min, y_max_lim),
      np.arange(x_min, x_max_lim),
      indexing='ij',
    )
    weights = exp_local / (local_mass + 1e-8)
  else:
    grid_y, grid_x = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    weights = exp_hm / (full_mass + 1e-8)

  exp_y = np.sum(grid_y * weights)
  exp_x = np.sum(grid_x * weights)
  return np.array([exp_x / width, exp_y / height], dtype=np.float32)


def decode_heatmaps(
  heatmaps: np.ndarray,
  params: DecodeParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """
  Decode (H, W, K) heatmaps to normalized keypoints (K, 2).

  Returns keypoints and the heatmap volume used for decode (cleaned when enabled).
  """
  params = params or DecodeParams.inference()
  _, _, num_keypoints = heatmaps.shape
  coords = np.zeros((num_keypoints, 2), dtype=np.float32)
  processed = np.zeros_like(heatmaps, dtype=np.float32)

  for k in range(num_keypoints):
    raw = heatmaps[:, :, k].astype(np.float32)
    hm = (
      isolate_peak_blob(raw, params.blob_threshold)
      if params.clean_blobs
      else raw
    )
    processed[:, :, k] = hm
    coords[k] = soft_argmax_2d(hm, params)

  return coords, processed
