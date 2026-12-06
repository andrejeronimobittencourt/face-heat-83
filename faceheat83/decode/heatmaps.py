"""Heatmap decoding."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from faceheat83.config import DecodeParams

LOG_FLOOR = 1e-10
MAX_OFFSET = 1.0
BLUR_TRUNCATE = 4.0


def modulate_heatmaps(heatmaps: np.ndarray, sigma: float) -> np.ndarray:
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


def _point_cells(points: np.ndarray, height: int, width: int) -> list[tuple[int, int]]:
  """Grid cell ``(y, x)`` under each finite in-crop normalized point."""
  cells: list[tuple[int, int]] = []
  for x_norm, y_norm in np.asarray(points, dtype=np.float64)[:, :2]:
    if not (np.isfinite(x_norm) and np.isfinite(y_norm)):
      continue
    if x_norm < 0.0 or y_norm < 0.0 or x_norm > 1.0 or y_norm > 1.0:
      continue
    cells.append((int(round(y_norm * (height - 1))), int(round(x_norm * (width - 1)))))
  return cells


def face_mask(depth: np.ndarray, landmark_points: np.ndarray) -> np.ndarray:
  values = np.asarray(depth, dtype=np.float32)
  height, width = values.shape
  finite = np.isfinite(values)
  face = np.zeros((height, width), dtype=bool)
  cells = [(y, x) for y, x in _point_cells(landmark_points, height, width) if finite[y, x]]
  if not cells:
    return face
  under_points = np.array([values[y, x] for y, x in cells], dtype=np.float32)
  median = float(np.median(under_points))
  closest = float(np.min(under_points))
  cap = median + (median - closest)
  candidate = finite & (values <= cap)
  stack = [(y, x) for y, x in cells if candidate[y, x]]
  for y, x in stack:
    face[y, x] = True
  while stack:
    y, x = stack.pop()
    for next_y, next_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
      if next_y < 0 or next_x < 0 or next_y >= height or next_x >= width:
        continue
      if face[next_y, next_x] or not candidate[next_y, next_x]:
        continue
      face[next_y, next_x] = True
      stack.append((next_y, next_x))
  return face


def _sample_one_depth_map(
  depth: np.ndarray,
  points: np.ndarray,
  landmark_points: np.ndarray,
) -> np.ndarray:
  values = np.asarray(depth, dtype=np.float32)
  height, width = values.shape
  out = np.full((len(points),), np.nan, dtype=np.float32)
  face = face_mask(values, landmark_points)
  face_y, face_x = np.nonzero(face)
  if face_x.size == 0:
    return out
  for index in range(len(points)):
    x_norm, y_norm = float(points[index, 0]), float(points[index, 1])
    if not (np.isfinite(x_norm) and np.isfinite(y_norm)):
      continue
    if x_norm < 0.0 or y_norm < 0.0 or x_norm > 1.0 or y_norm > 1.0:
      continue
    grid_x = x_norm * (width - 1)
    grid_y = y_norm * (height - 1)
    left = min(max(int(np.floor(grid_x)), 0), width - 1)
    top = min(max(int(np.floor(grid_y)), 0), height - 1)
    right = min(left + 1, width - 1)
    bottom = min(top + 1, height - 1)
    corners_are_face = (
      right > left
      and bottom > top
      and bool(face[top, left] and face[top, right] and face[bottom, left] and face[bottom, right])
    )
    if corners_are_face:
      toward_right = grid_x - left
      toward_bottom = grid_y - top
      upper = (1.0 - toward_right) * float(values[top, left]) + toward_right * float(values[top, right])
      lower = (1.0 - toward_right) * float(values[bottom, left]) + toward_right * float(values[bottom, right])
      out[index] = np.float32((1.0 - toward_bottom) * upper + toward_bottom * lower)
      continue
    distance_squared = (face_x - grid_x) ** 2 + (face_y - grid_y) ** 2
    nearest = int(np.argmin(distance_squared))
    out[index] = values[face_y[nearest], face_x[nearest]]
  return out


def sample_map_at_points(maps: np.ndarray, points: np.ndarray) -> np.ndarray:
  channels, height, width = maps.shape
  if height < 1 or width < 1 or len(points) == 0:
    return np.full((len(points),), np.nan, dtype=np.float32)
  if channels == 1:
    return _sample_one_depth_map(maps[0], points, points)
  out = np.full((len(points),), np.nan, dtype=np.float32)
  for index in range(len(points)):
    map_index = min(index, channels - 1)
    out[index] = _sample_one_depth_map(maps[map_index], points[index:index + 1], points)[0]
  return out
