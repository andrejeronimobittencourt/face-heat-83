"""Training data generator and Gaussian heatmap targets."""

from pathlib import Path

import numpy as np
from keras.utils import Sequence  # type: ignore
from PIL import Image

from faceheat78.config import HEATMAP_SIZE, INPUT_SIZE, NUM_KEYPOINTS


def generate_gaussian_heatmap(
  center: tuple[float, float],
  output_size: tuple[int, int],
  sigma: float,
) -> np.ndarray:
  """Build a normalized 2D Gaussian heatmap for one keypoint."""
  xs = np.linspace(0, output_size[1] - 1, output_size[1], dtype=np.float32)
  ys = np.linspace(0, output_size[0] - 1, output_size[0], dtype=np.float32)
  xx, yy = np.meshgrid(xs, ys)
  cx = center[0] * (output_size[1] - 1)
  cy = center[1] * (output_size[0] - 1)
  hm = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
  return hm / np.max(hm)


class KeypointDataGenerator(Sequence):
  """Batch loader: stretch-resized images and Gaussian heatmap targets."""

  def __init__(
    self,
    df,
    batch_size: int,
    input_size=INPUT_SIZE,
    heatmap_size: tuple[int, int] = HEATMAP_SIZE,
    num_keypoints: int = NUM_KEYPOINTS,
    sigma: float = 2.0,
    image_dir: str | Path = Path('data') / 'images',
    **kwargs,
  ):
    super().__init__(**kwargs)
    self.df = df.reset_index(drop=True)
    self.batch_size = batch_size
    self.input_size = input_size
    self.heatmap_size = heatmap_size
    self.num_keypoints = num_keypoints
    self.sigma = sigma
    self.image_dir = Path(image_dir)

  def __len__(self) -> int:
    return int(np.ceil(len(self.df) / self.batch_size))

  def __getitem__(self, idx: int):
    batch = self.df.iloc[idx * self.batch_size : (idx + 1) * self.batch_size]
    inputs = np.zeros((len(batch), *self.input_size, 3), dtype=np.float32)
    targets = np.zeros(
      (len(batch), *self.heatmap_size, self.num_keypoints),
      dtype=np.float32,
    )

    for i, row in enumerate(batch.itertuples()):
      image_path = self.image_dir / Path(row.Image).name
      try:
        img = Image.open(image_path).convert('RGB')
      except FileNotFoundError:
        img = Image.open(row.Image).convert('RGB')

      img = img.resize(self.input_size, Image.Resampling.BILINEAR)
      inputs[i] = np.array(img, dtype=np.float32) / 255.0

      keypoints = np.array(row[2:]).reshape(self.num_keypoints, 2)
      for j, (xn, yn) in enumerate(keypoints):
        if not (np.isnan(xn) or np.isnan(yn)):
          targets[i, :, :, j] = generate_gaussian_heatmap(
            (xn, yn),
            self.heatmap_size,
            self.sigma,
          )

    return inputs, targets
