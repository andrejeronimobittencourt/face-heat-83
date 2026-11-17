"""Keypoint CSV format: parsing, validation and image path resolution.

One row per face image::

  Image,x_000,y_000,x_001,y_001,...,x_082,y_082

- ``Image``: image path. Resolved as given (absolute, or relative to the image
  directory), then by basename under the image directory.
- ``x_<i>``, ``y_<i>``: point ``i`` of the 83-point schema (``faceheat83.schema``),
  normalized as ``pixel / image width`` and ``pixel / image height`` with pixel
  centres on integers (the centre of the top-left pixel is ``0, 0``).
- An empty cell (or ``nan``) marks a missing point; it gets no heatmap target.
- Any other columns are ignored.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from faceheat83.schema import NUM_KEYPOINTS, xy_column_names

IMAGE_COLUMN = 'Image'
MISSING_VALUES = frozenset({'', 'nan', 'NaN', 'NAN'})


class KeypointCsvError(ValueError):
  """The keypoint CSV does not follow the expected format."""


@dataclass(frozen=True)
class KeypointRecord:
  """One labeled face: image reference + ``(NUM_KEYPOINTS, 2)`` normalized points."""

  image: str
  points: np.ndarray


def validate_header(fieldnames: list[str] | None, csv_path: Path) -> None:
  """Require the ``Image`` column and every schema coordinate column.

  Raises:
    KeypointCsvError: Missing columns (lists the first few).
  """
  present = set(fieldnames or [])
  required = [IMAGE_COLUMN, *xy_column_names()]
  missing = [column for column in required if column not in present]
  if missing:
    preview = ', '.join(missing[:6]) + (' …' if len(missing) > 6 else '')
    raise KeypointCsvError(
      f'{csv_path}: missing {len(missing)} required column(s): {preview}. '
      f'Expected {IMAGE_COLUMN} plus x_000,y_000 … '
      f'x_{NUM_KEYPOINTS - 1:03d},y_{NUM_KEYPOINTS - 1:03d}.'
    )


def _parse_value(raw: str | None, csv_path: Path, line: int, column: str) -> float:
  if raw is None or raw.strip() in MISSING_VALUES:
    return math.nan
  try:
    value = float(raw)
  except ValueError as error:
    raise KeypointCsvError(
      f'{csv_path}:{line}: column {column} is not a number: {raw!r}'
    ) from error
  if not math.isfinite(value):
    raise KeypointCsvError(f'{csv_path}:{line}: column {column} is not finite: {raw!r}')
  return value


def parse_row(row: dict[str, str], csv_path: Path, line: int) -> KeypointRecord:
  """Parse one CSV row into a ``KeypointRecord``.

  A point is kept only when both coordinates are present; a half-filled pair is
  rejected because it is almost always a column shift.

  Raises:
    KeypointCsvError: Empty image cell, non-numeric value or half-filled point.
  """
  image = (row.get(IMAGE_COLUMN) or '').strip()
  if not image:
    raise KeypointCsvError(f'{csv_path}:{line}: empty {IMAGE_COLUMN} cell')
  points = np.full((NUM_KEYPOINTS, 2), np.nan, dtype=np.float32)
  for index in range(NUM_KEYPOINTS):
    x_col, y_col = f'x_{index:03d}', f'y_{index:03d}'
    x = _parse_value(row.get(x_col), csv_path, line, x_col)
    y = _parse_value(row.get(y_col), csv_path, line, y_col)
    if math.isnan(x) != math.isnan(y):
      raise KeypointCsvError(
        f'{csv_path}:{line}: point {index} has only one of {x_col} / {y_col}'
      )
    points[index] = (x, y)
  return KeypointRecord(image=image, points=points)


def load_keypoint_csv(csv_path: str | Path, min_points: int = 1) -> list[KeypointRecord]:
  """Load and validate a keypoint CSV.

  Args:
    csv_path: CSV in the format described in this module.
    min_points: Rows with fewer present points are skipped (and counted).

  Raises:
    FileNotFoundError: Missing CSV.
    KeypointCsvError: Malformed header / values, or no usable rows.
  """
  csv_path = Path(csv_path)
  if not csv_path.is_file():
    raise FileNotFoundError(f'Keypoint CSV not found: {csv_path}')
  records: list[KeypointRecord] = []
  skipped = 0
  with csv_path.open('r', newline='', encoding='utf-8') as handle:
    reader = csv.DictReader(handle)
    validate_header(reader.fieldnames, csv_path)
    for line, row in enumerate(reader, start=2):
      record = parse_row(row, csv_path, line)
      if int(np.sum(~np.isnan(record.points[:, 0]))) < min_points:
        skipped += 1
        continue
      records.append(record)
  if not records:
    raise KeypointCsvError(f'{csv_path}: no rows with at least {min_points} points')
  if skipped:
    print(f'Skipped {skipped} rows with fewer than {min_points} points')
  return records


def resolve_image_path(image_dir: str | Path, image: str) -> Path:
  """Locate an image referenced by the ``Image`` column.

  Order: ``Image`` as given if absolute, ``image_dir / Image``, then
  ``image_dir / basename(Image)``, then ``Image`` relative to the working
  directory.

  Raises:
    FileNotFoundError: None of the candidates exist.
  """
  image_dir = Path(image_dir)
  reference = Path(image)
  candidates = [image_dir / reference, image_dir / reference.name, reference]
  if reference.is_absolute():
    candidates.insert(0, reference)
  for candidate in candidates:
    if candidate.is_file():
      return candidate
  raise FileNotFoundError(f'Image {image!r} not found (looked under {image_dir})')
