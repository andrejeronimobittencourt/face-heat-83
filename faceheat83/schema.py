"""83-point facial landmark schema: channel order, names, regions, mirror pairs.

"Right" / "left" are the subject's sides, so the subject's right eye appears on
the image-left in a non-mirrored photo. Left-side groups list their points in
mirror order of the right-side groups, so a horizontal flip maps the ``i``-th
point of a right group onto the ``i``-th point of the matching left group.

====== ==================== ===================================================
Index  Region               Points
====== ==================== ===================================================
0-32   ``contour``          Face contour. 0 = chin centre, 1-16 run up the
                            image-left jaw, 17-32 up the image-right jaw
                            (1 ↔ 17, …, 16 ↔ 32 are mirror pairs).
33-41  ``brow_right``       Right eyebrow contour (9).
42-50  ``brow_left``        Left eyebrow contour (9), mirror order of 33-41.
51-58  ``eye_right``        Right eye ring: outer corner, upper outer, upper
                            mid, upper inner, inner corner, lower inner,
                            lower mid, lower outer.
59-66  ``eye_left``         Left eye ring, same order as 51-58.
67-74  ``mouth_inner``      Inner-mouth (aperture) ring, no outer lip line:
                            right corner, upper right, upper mid, upper left,
                            left corner, lower left, lower mid, lower right.
75-80  ``nose``             Bridge top, bridge mid, tip, base (subnasale),
                            right alar, left alar.
81-82  ``iris``             Right, left iris centre.
====== ==================== ===================================================

Run ``python describe_schema.py`` to print the table, or
``python describe_schema.py --json schema.json`` to export it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1

REGIONS: dict[str, range] = {
  'contour': range(0, 33),
  'brow_right': range(33, 42),
  'brow_left': range(42, 51),
  'eye_right': range(51, 59),
  'eye_left': range(59, 67),
  'mouth_inner': range(67, 75),
  'nose': range(75, 81),
  'iris': range(81, 83),
}

NUM_KEYPOINTS = sum(len(channels) for channels in REGIONS.values())  # 83

_EYE_RING = (
  'outer', 'upper_outer', 'upper_mid', 'upper_inner',
  'inner', 'lower_inner', 'lower_mid', 'lower_outer',
)

POINT_NAMES: tuple[str, ...] = (
  tuple(f'contour_{i:02d}' for i in range(33))
  + tuple(f'brow_r_{i}' for i in range(9))
  + tuple(f'brow_l_{i}' for i in range(9))
  + tuple(f'eye_r_{name}' for name in _EYE_RING)
  + tuple(f'eye_l_{name}' for name in _EYE_RING)
  + (
    'mouth_inner_corner_r', 'mouth_inner_upper_r', 'mouth_inner_upper_mid',
    'mouth_inner_upper_l', 'mouth_inner_corner_l', 'mouth_inner_lower_l',
    'mouth_inner_lower_mid', 'mouth_inner_lower_r',
  )
  + (
    'nose_bridge_top', 'nose_bridge_mid', 'nose_tip', 'nose_base',
    'nose_alar_r', 'nose_alar_l',
  )
  + ('iris_r', 'iris_l')
)

IRIS_RIGHT = 81
IRIS_LEFT = 82

# Upper / lower eyelid points, paired top-to-bottom (outer, mid, inner); useful
# for eye-openness / blink measures.
RIGHT_EYE_UPPER_LID: tuple[int, ...] = (52, 53, 54)
RIGHT_EYE_LOWER_LID: tuple[int, ...] = (58, 57, 56)
LEFT_EYE_UPPER_LID: tuple[int, ...] = (60, 61, 62)
LEFT_EYE_LOWER_LID: tuple[int, ...] = (66, 65, 64)


def _build_flip_indices() -> tuple[int, ...]:
  """Mirror partner of every channel, from the region layout above."""
  dest = list(range(NUM_KEYPOINTS))

  def swap(a: int, b: int) -> None:
    dest[a], dest[b] = b, a

  for offset in range(16):
    swap(1 + offset, 17 + offset)
  for offset in range(9):
    swap(33 + offset, 42 + offset)
  for offset in range(8):
    swap(51 + offset, 59 + offset)
  swap(67, 71)  # inner-mouth corners
  swap(68, 70)  # upper right / upper left
  swap(72, 74)  # lower left / lower right
  swap(79, 80)  # alar right / left
  swap(IRIS_RIGHT, IRIS_LEFT)
  return tuple(dest)


FLIP_INDICES: tuple[int, ...] = _build_flip_indices()


def check_schema() -> None:
  """Assert the schema tables are internally consistent.

  Raises:
    ValueError: Names / regions / flip map disagree on the channel count, or the
      flip map is not a self-inverse permutation.
  """
  covered = sorted(index for channels in REGIONS.values() for index in channels)
  if covered != list(range(NUM_KEYPOINTS)):
    raise ValueError('REGIONS must cover every channel exactly once')
  if len(POINT_NAMES) != NUM_KEYPOINTS or len(set(POINT_NAMES)) != NUM_KEYPOINTS:
    raise ValueError('POINT_NAMES must name every channel exactly once')
  if sorted(FLIP_INDICES) != list(range(NUM_KEYPOINTS)):
    raise ValueError('flip map is not a permutation')
  if any(FLIP_INDICES[FLIP_INDICES[i]] != i for i in range(NUM_KEYPOINTS)):
    raise ValueError('flip map is not an involution')


check_schema()


def region_of(index: int) -> str:
  """Region name of a channel index."""
  for region, channels in REGIONS.items():
    if index in channels:
      return region
  raise IndexError(f'channel {index} is outside 0..{NUM_KEYPOINTS - 1}')


def xy_column_names(num_keypoints: int = NUM_KEYPOINTS) -> list[str]:
  """CSV coordinate columns in order: ``x_000, y_000, …, x_082, y_082``."""
  columns: list[str] = []
  for index in range(num_keypoints):
    columns.append(f'x_{index:03d}')
    columns.append(f'y_{index:03d}')
  return columns


def mirror_normalized_x(x: np.ndarray | float, image_width: int) -> np.ndarray | float:
  """Normalized x after a horizontal image mirror.

  Coordinates are ``pixel / width`` with pixel centres on integers, and a mirror
  maps pixel ``i`` to ``width - 1 - i``, so ``x`` becomes ``(width - 1) / width - x``.
  ``1 - x`` would be off by one pixel.
  """
  return (image_width - 1) / image_width - x


def validate_flip_map(
  points: np.ndarray,
  image_width: int,
  max_residual: float = 0.01,
) -> float:
  """Check the mirror pairs against a dataset; return the worst residual.

  Compares each channel's median position with its mirrored partner's median.
  On roughly centred face crops they coincide; a large residual means the CSV
  channel order does not follow this schema, and flip augmentation would teach
  the model swapped points.

  Args:
    points: ``(N, NUM_KEYPOINTS, 2)`` normalized labels (NaN = missing).
    image_width: Pixel width the labels are normalized by.
    max_residual: Largest allowed residual, in normalized units.

  Raises:
    ValueError: If any channel exceeds ``max_residual``.
  """
  median = np.nanmedian(points, axis=0)
  mirrored = median.copy()
  mirrored[:, 0] = mirror_normalized_x(mirrored[:, 0], image_width)
  residual = np.linalg.norm(median[np.asarray(FLIP_INDICES)] - mirrored, axis=1)
  worst = float(np.nanmax(residual))
  if worst > max_residual:
    bad = [
      f'{index} ({POINT_NAMES[index]})'
      for index in np.where(residual > max_residual)[0].tolist()
    ]
    raise ValueError(
      f'Mirror pairs disagree with the labels (worst {worst:.4f} > {max_residual}) '
      f'on channels {bad}. Check the CSV channel order against faceheat83/schema.py, '
      'or train with --no-flip if your crops are not roughly centred.'
    )
  return worst


def describe() -> dict[str, object]:
  """Schema as a JSON-serializable dict."""
  return {
    'schema_version': SCHEMA_VERSION,
    'num_keypoints': NUM_KEYPOINTS,
    'points': [
      {
        'index': index,
        'name': POINT_NAMES[index],
        'region': region_of(index),
        'flip_partner': FLIP_INDICES[index],
      }
      for index in range(NUM_KEYPOINTS)
    ],
  }


def format_table() -> str:
  """Human-readable channel table: index, name, region, mirror partner."""
  lines = [f'{"index":>5}  {"name":<24} {"region":<12} flip']
  for index in range(NUM_KEYPOINTS):
    lines.append(
      f'{index:>5}  {POINT_NAMES[index]:<24} {region_of(index):<12} '
      f'{FLIP_INDICES[index]}'
    )
  return '\n'.join(lines)


def write_json(path: str | Path) -> Path:
  """Write ``describe()`` to ``path`` as JSON; returns the path."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(describe(), indent=2) + '\n', encoding='utf-8')
  return path
