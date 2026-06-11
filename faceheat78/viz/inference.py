"""Visualization helpers for inference output."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import zoom

from faceheat78.config import INPUT_SIZE


def upsample_heatmaps(heatmaps: np.ndarray, target_size=INPUT_SIZE) -> np.ndarray:
  """Upsample (H, W, K) heatmaps to match the model input resolution."""
  heatmaps = heatmaps.astype(np.float32)
  zoom_y = target_size[1] / heatmaps.shape[0]
  zoom_x = target_size[0] / heatmaps.shape[1]
  return zoom(heatmaps, (zoom_y, zoom_x, 1), order=1)


def merged_heatmap(heatmaps: np.ndarray, target_size=INPUT_SIZE) -> np.ndarray:
  """Merge keypoint heatmaps with a per-pixel maximum."""
  resized = upsample_heatmaps(heatmaps, target_size)
  merged = np.max(resized, axis=-1)
  peak = np.max(merged)
  if peak > 0:
    merged = merged / peak
  return merged


def render_landmarks_and_heatmaps(
  image: np.ndarray,
  keypoints_px: np.ndarray,
  heatmap_overlay: np.ndarray,
):
  """Side-by-side landmarks and heatmap overlay figure."""
  fig, axes = plt.subplots(1, 2, figsize=(10, 5), dpi=120)

  axes[0].imshow(image)
  axes[0].scatter(
    keypoints_px[:, 0],
    keypoints_px[:, 1],
    s=12,
    c='#e63946',
    marker='o',
    linewidths=0,
  )
  axes[0].set_title('Landmarks', fontsize=13, pad=8)
  axes[0].axis('off')

  axes[1].imshow(image)
  axes[1].imshow(heatmap_overlay, cmap='jet', alpha=0.5)
  axes[1].set_title('Heatmaps', fontsize=13, pad=8)
  axes[1].axis('off')

  fig.subplots_adjust(wspace=0.04, left=0.02, right=0.98, top=0.92, bottom=0.02)
  return fig
