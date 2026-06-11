"""Image loading and keypoint coordinate scaling."""

from pathlib import Path

import numpy as np
from PIL import Image

from faceheat78.config import INPUT_SIZE


def load_stretched_rgb(image_path: str | Path, size=INPUT_SIZE) -> np.ndarray:
  """Open RGB image, stretch-resize, normalize to [0, 1]."""
  img = Image.open(image_path).convert('RGB')
  img = img.resize(size, Image.Resampling.BILINEAR)
  return np.array(img, dtype=np.float32) / 255.0


def load_original_and_stretched(
  image_path: str | Path,
  size=INPUT_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
  """Return (original RGB array, stretch-resized model input)."""
  orig = Image.open(image_path).convert('RGB')
  stretched = orig.resize(size, Image.Resampling.BILINEAR)
  return (
    np.array(orig),
    np.array(stretched, dtype=np.float32) / 255.0,
  )


def normalized_to_canvas(
  keypoints: np.ndarray,
  canvas_size=INPUT_SIZE,
) -> np.ndarray:
  """Scale normalized (K, 2) keypoints to canvas pixel coordinates."""
  return keypoints * np.array(canvas_size, dtype=np.float32)


def canvas_to_original(
  keypoints_canvas: np.ndarray,
  orig_width: int,
  orig_height: int,
  canvas_size=INPUT_SIZE,
) -> np.ndarray:
  """Map canvas pixel keypoints back to original image coordinates."""
  scale = np.array(
    [orig_width / canvas_size[0], orig_height / canvas_size[1]],
    dtype=np.float32,
  )
  return keypoints_canvas * scale
