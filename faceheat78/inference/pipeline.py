"""Single-image inference pipeline (stretch resize, predict, decode)."""

from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model  # type: ignore

from faceheat78.config import DecodeParams, Paths
from faceheat78.decode.heatmaps import decode_heatmaps
from faceheat78.io.images import load_stretched_rgb, normalized_to_canvas
from faceheat78.viz.inference import merged_heatmap, render_landmarks_and_heatmaps


def load_model_from_path(model_path: str | Path):
  """Load a saved Keras model."""
  return load_model(model_path)


def predict_on_image(
  model,
  image_path: str | Path,
  decode_params: DecodeParams | None = None,
) -> dict:
  """
  Run inference on one image.

  Returns a dict with canvas image, keypoints (normalized and pixel), heatmaps.
  """
  decode_params = decode_params or DecodeParams.inference()
  image = load_stretched_rgb(image_path)
  heatmaps = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
  keypoints, cleaned_heatmaps = decode_heatmaps(heatmaps, decode_params)

  return {
    'image': image,
    'heatmaps': heatmaps,
    'cleaned_heatmaps': cleaned_heatmaps,
    'keypoints_normalized': keypoints,
    'keypoints_canvas': normalized_to_canvas(keypoints),
    'heatmap_overlay': merged_heatmap(cleaned_heatmaps),
  }


def run_infer_cli(
  image_path: str | Path,
  model_path: str | Path | None = None,
  output_path: str | Path | None = None,
):
  """CLI helper: load model, infer, show or save comparison figure."""
  import matplotlib.pyplot as plt

  model_path = Path(model_path or Paths().stacked_hourglass)
  model = load_model_from_path(model_path)
  print('Model loaded successfully.')
  result = predict_on_image(model, image_path)
  fig = render_landmarks_and_heatmaps(
    result['image'],
    result['keypoints_canvas'],
    result['heatmap_overlay'],
  )

  if output_path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches='tight', pad_inches=0.05)
    print(f'Saved plot to {output_path}')
  else:
    plt.show()

  return result
