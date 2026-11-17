"""Single-image inference pipeline (stretch resize, predict, sub-pixel decode)."""

from pathlib import Path

import numpy as np
import torch

from faceheat83.config import DecodeParams, Paths
from faceheat83.decode.heatmaps import decode_heatmaps
from faceheat83.io.images import (
  canvas_to_original,
  load_original_and_stretched,
  normalized_to_canvas,
)
from faceheat83.training.checkpoints import LoadedModel, load_model
from faceheat83.training.loop import resolve_device
from faceheat83.viz.inference import merged_heatmap, render_landmarks_and_heatmaps


def load_model_from_path(model_path: str | Path, device: str = 'auto') -> LoadedModel:
  """Load a trained ``.pt`` checkpoint (``train.py`` / ``distill.py``) for inference."""
  return load_model(model_path, resolve_device(device))


@torch.no_grad()
def predict_on_image(
  loaded: LoadedModel,
  image_path: str | Path,
  decode_params: DecodeParams | None = None,
) -> dict:
  """Run inference on one image.

  The image is stretch-resized to the model input (as in training). Returns:

  - ``image``: ``(224, 224, 3)`` model input in ``[0, 1]``
  - ``heatmaps``: ``(56, 56, K)`` raw heatmaps
  - ``keypoints_normalized``: ``(K, 2)`` as ``pixel / size`` (NaN = not found)
  - ``keypoints_canvas``: ``(K, 2)`` pixels on the 224 input
  - ``keypoints_original``: ``(K, 2)`` pixels on the original image
  - ``keypoint_confidences``: ``(K,)`` heatmap peak height in ``[0, 1]``
  - ``heatmap_overlay``: merged heatmaps upsampled to the input size
  """
  decode_params = decode_params or DecodeParams.inference(sigma=loaded.sigma)
  original, image = load_original_and_stretched(image_path)
  batch = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(loaded.device)
  with torch.autocast(loaded.device.type, enabled=loaded.device.type == 'cuda'):
    output = loaded.model(batch)
  heatmaps = output[0].float().cpu().numpy()
  keypoints, confidences = decode_heatmaps(heatmaps, decode_params)
  canvas = normalized_to_canvas(keypoints)
  heatmaps_hwk = np.transpose(heatmaps, (1, 2, 0))

  return {
    'image': image,
    'heatmaps': heatmaps_hwk,
    'keypoints_normalized': keypoints,
    'keypoints_canvas': canvas,
    'keypoints_original': canvas_to_original(canvas, original.shape[1], original.shape[0]),
    'keypoint_confidences': confidences,
    'heatmap_overlay': merged_heatmap(np.clip(heatmaps_hwk, 0.0, None)),
  }


def run_infer_cli(
  image_path: str | Path,
  model_path: str | Path | None = None,
  output_path: str | Path | None = None,
  device: str = 'auto',
):
  """CLI helper: load model, infer, show or save comparison figure."""
  import matplotlib.pyplot as plt

  model_path = Path(model_path or Paths().stacked_hourglass)
  loaded = load_model_from_path(model_path, device)
  print(
    f'Model loaded: {model_path} (stacks={loaded.meta.get("stacks")}, '
    f'epoch={loaded.meta.get("epoch")})'
  )
  result = predict_on_image(loaded, image_path)
  found = int(np.sum(np.isfinite(result['keypoints_normalized'][:, 0])))
  print(f'{found}/{len(result["keypoints_normalized"])} keypoints found')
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
