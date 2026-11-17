"""Visualization helpers for inference output."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import zoom

from faceheat83.config import INPUT_SIZE

PANEL_HEIGHT_IN = 4.6
TITLE_HEIGHT_IN = 0.4
PANEL_GAP_IN = 0.06
FIGURE_DPI = 120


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
  """Side-by-side landmarks and heatmap overlay figure.

  The figure is sized from the image aspect ratio so both panels sit next to
  each other separated by a thin gap, whatever the image shape.
  """
  height_px, width_px = image.shape[:2]
  panel_width_in = PANEL_HEIGHT_IN * width_px / height_px
  fig_width_in = 2 * panel_width_in + PANEL_GAP_IN
  fig_height_in = PANEL_HEIGHT_IN + TITLE_HEIGHT_IN
  fig = plt.figure(figsize=(fig_width_in, fig_height_in), dpi=FIGURE_DPI)
  panel_width = panel_width_in / fig_width_in
  panel_height = PANEL_HEIGHT_IN / fig_height_in
  axes = [
    fig.add_axes([0.0, 0.0, panel_width, panel_height]),
    fig.add_axes([1.0 - panel_width, 0.0, panel_width, panel_height]),
  ]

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
  return fig
