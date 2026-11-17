"""Checkpoint format, compatibility checks, resume state and model loading.

Two files per run:

- ``<name>.pt``: best weights by validation loss + metadata (for inference and
  as a distillation teacher).
- ``<name>.last.pt``: full training state after every epoch (weights,
  optimizer, LR scheduler, AMP scaler, epoch, best loss); resumed automatically.

Metadata records everything needed to rebuild and decode the model, so
inference never has to guess stacks, width, or heatmap sigma.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from faceheat83.config import HEATMAP_SIZE, INPUT_SIZE
from faceheat83.models.hourglass import build_hourglass
from faceheat83.schema import NUM_KEYPOINTS, SCHEMA_VERSION

CHECKPOINT_FORMAT_VERSION = 1
# Keys that must match for weights / training state to be reused.
COMPATIBILITY_KEYS = (
  'num_keypoints',
  'schema_version',
  'stacks',
  'filters',
  'input_size',
  'heatmap_size',
  'sigma',
  'lr_schedule',
)


def checkpoint_meta(
  *,
  stacks: int,
  filters: int,
  sigma: float,
  lr_schedule: str,
) -> dict[str, object]:
  """Metadata stored in every checkpoint of a run."""
  return {
    'format_version': CHECKPOINT_FORMAT_VERSION,
    'schema_version': SCHEMA_VERSION,
    'num_keypoints': NUM_KEYPOINTS,
    'stacks': int(stacks),
    'filters': int(filters),
    'input_size': list(INPUT_SIZE),
    'heatmap_size': list(HEATMAP_SIZE),
    'sigma': float(sigma),
    'lr_schedule': lr_schedule,
  }


def last_checkpoint_path(path: Path) -> Path:
  """Full-state checkpoint written every epoch next to ``path``."""
  path = Path(path)
  return path.with_name(f'{path.stem}.last{path.suffix}')


def _normalized(value: object) -> object:
  return list(value) if isinstance(value, tuple) else value


def assert_compatible(path: Path, checkpoint: dict, meta: dict[str, object]) -> None:
  """Refuse to reuse a checkpoint written for another schema / recipe.

  Raises:
    RuntimeError: Lists every mismatching key as ``(found, expected)``.
  """
  mismatched = {
    key: (checkpoint.get(key), meta[key])
    for key in COMPATIBILITY_KEYS
    if key in meta and _normalized(checkpoint.get(key)) != _normalized(meta[key])
  }
  if mismatched:
    raise RuntimeError(
      f'{path} is incompatible with this run {mismatched} (found, expected). '
      'Pass --fresh to start over, or --output to write elsewhere.'
    )


def save_checkpoint(path: Path, payload: dict) -> None:
  """Write atomically so an interrupted save never corrupts the previous file."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = path.with_name(path.name + '.tmp')
  torch.save(payload, tmp_path)
  os.replace(tmp_path, path)


def read_resume_state(
  output_path: Path,
  meta: dict[str, object],
  device: torch.device,
  fresh: bool,
) -> dict | None:
  """Return the ``.last`` training state to resume from, or None to start fresh.

  Raises:
    RuntimeError: Existing checkpoints are incompatible, or a best checkpoint
      exists without resumable state (pass ``--fresh`` to overwrite).
  """
  if fresh:
    return None
  output_path = Path(output_path)
  last_path = last_checkpoint_path(output_path)
  if output_path.is_file():
    assert_compatible(
      output_path,
      torch.load(output_path, map_location='cpu', weights_only=False),
      meta,
    )
  if last_path.is_file():
    state = torch.load(last_path, map_location=device, weights_only=False)
    assert_compatible(last_path, state, meta)
    return state
  if output_path.is_file():
    raise RuntimeError(
      f'{output_path} exists but has no resumable state ({last_path.name}). '
      'Pass --fresh to overwrite it.'
    )
  return None


@dataclass(frozen=True)
class LoadedModel:
  """Model in eval mode + the metadata it was trained with."""

  model: nn.Module
  meta: dict
  device: torch.device

  @property
  def sigma(self) -> float:
    """Heatmap Gaussian sigma the model was trained with (needed to decode)."""
    return float(self.meta.get('sigma', 2.0))


def load_model(path: str | Path, device: torch.device) -> LoadedModel:
  """Rebuild a trained hourglass from a ``.pt`` checkpoint.

  Raises:
    FileNotFoundError: Missing checkpoint.
    RuntimeError: Checkpoint predicts a different number of points than the
      schema, or was written for another schema version.
  """
  path = Path(path)
  if not path.is_file():
    raise FileNotFoundError(f'Model checkpoint not found: {path}')
  checkpoint = torch.load(path, map_location=device, weights_only=False)
  if 'model' not in checkpoint:
    raise RuntimeError(f'{path} is not a training checkpoint (no "model" weights)')
  num_keypoints = int(checkpoint.get('num_keypoints', -1))
  if num_keypoints != NUM_KEYPOINTS:
    raise RuntimeError(
      f'{path} predicts {num_keypoints} points; this schema has {NUM_KEYPOINTS}.'
    )
  schema_version = checkpoint.get('schema_version', SCHEMA_VERSION)
  if schema_version != SCHEMA_VERSION:
    raise RuntimeError(
      f'{path} uses schema version {schema_version}; expected {SCHEMA_VERSION}.'
    )
  filters = checkpoint.get('filters')
  model = build_hourglass(
    num_keypoints,
    int(checkpoint.get('stacks', 2)),
    None if filters is None else int(filters),
  ).to(device)
  model.load_state_dict(checkpoint['model'])
  model.eval()
  meta = {key: value for key, value in checkpoint.items() if key not in ('model',)}
  return LoadedModel(model=model, meta=meta, device=device)
