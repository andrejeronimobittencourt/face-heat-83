"""Shared configuration and defaults."""

from dataclasses import dataclass
from pathlib import Path

INPUT_SIZE = (224, 224)
HEATMAP_SIZE = (56, 56)
NUM_KEYPOINTS = 78


@dataclass(frozen=True)
class Paths:
  """Default filesystem paths (all relative to repo root)."""

  models_dir: Path = Path('models')
  assets_dir: Path = Path('assets')
  data_dir: Path = Path('data')
  csv: Path = Path('data') / 'keypoints.csv'
  image_dir: Path = Path('data') / 'images'
  stacked_hourglass: Path = Path('models') / 'stacked_hourglass.keras'
  hourglass_student: Path = Path('models') / 'hourglass_student.keras'


@dataclass(frozen=True)
class TrainingConfig:
  """Training hyperparameters."""

  sigma: float = 2.0
  batch_size: int = 8
  epochs: int = 5
  validation_split: float = 0.15
  learning_rate: float = 1e-3
  hourglass_filters: int = 32
  hourglass_depth: int = 3
  teacher_stacks: int = 2
  student_stacks: int = 1


@dataclass(frozen=True)
class DecodeParams:
  """Heatmap decode settings."""

  window_size: int = 7
  beta: float = 10.0
  mass_threshold: float = 0.5
  blob_threshold: float = 0.2
  clean_blobs: bool = True
  gaussian_local: bool = False

  @classmethod
  def inference(cls) -> 'DecodeParams':
    """Blob-cleaned decode for single-image inference."""
    return cls()
