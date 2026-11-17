"""Shared configuration and defaults."""

from dataclasses import dataclass
from pathlib import Path

from faceheat83.schema import NUM_KEYPOINTS

INPUT_SIZE = (224, 224)
HEATMAP_SIZE = (56, 56)

__all__ = [
  'HEATMAP_SIZE',
  'INPUT_SIZE',
  'NUM_KEYPOINTS',
  'DecodeParams',
  'Paths',
  'TrainingConfig',
]


@dataclass(frozen=True)
class Paths:
  """Default filesystem paths (all relative to repo root)."""

  models_dir: Path = Path('models')
  assets_dir: Path = Path('assets')
  data_dir: Path = Path('data')
  csv: Path = Path('data') / 'keypoints.csv'
  image_dir: Path = Path('data') / 'images'
  stacked_hourglass: Path = Path('models') / 'stacked_hourglass.pt'
  hourglass_student: Path = Path('models') / 'hourglass_student.pt'


@dataclass(frozen=True)
class TrainingConfig:
  """Training hyperparameters (CLI defaults for ``train.py`` / ``distill.py``)."""

  sigma: float = 2.0
  batch_size: int = 32
  epochs: int = 40
  validation_split: float = 0.15
  learning_rate: float = 1e-3
  min_learning_rate: float = 1e-6
  lr_schedule: str = 'cosine'
  plateau_factor: float = 0.2
  plateau_patience: int = 5
  teacher_stacks: int = 2
  student_stacks: int = 1
  distill_alpha: float = 0.5
  distill_plateau_factor: float = 0.5
  distill_plateau_patience: int = 3
  flip_tolerance: float = 0.01
  workers: int = 4
  seed: int = 42


@dataclass(frozen=True)
class DecodeParams:
  """Heatmap decode settings.

  ``sigma`` must match the Gaussian the model was trained with (stored in the
  checkpoint); ``min_peak`` is the heatmap peak below which a point is reported
  as missing (NaN).
  """

  sigma: float = 2.0
  min_peak: float = 1e-6

  @classmethod
  def inference(cls, sigma: float = 2.0) -> 'DecodeParams':
    """Decode settings for single-image inference."""
    return cls(sigma=sigma)
