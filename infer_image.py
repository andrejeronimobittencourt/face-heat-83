#!/usr/bin/env python3
"""Predict the 83 facial keypoints on a single image."""

import argparse
from pathlib import Path

from faceheat83.config import Paths
from faceheat83.inference.pipeline import run_infer_cli


def parse_args():
  paths = Paths()
  parser = argparse.ArgumentParser(description='Predict facial keypoints on one image.')
  parser.add_argument('--image', required=True, help='Path to the input image.')
  parser.add_argument(
    '--model',
    default=str(paths.stacked_hourglass),
    help=f'Path to a trained .pt checkpoint (default: {paths.stacked_hourglass}).',
  )
  parser.add_argument('--output', help='Optional path to save the plot.')
  parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
  return parser.parse_args()


def main():
  args = parse_args()
  image_path = Path(args.image)
  model_path = Path(args.model)

  if not model_path.is_file():
    raise FileNotFoundError(f'Model file not found: {model_path}')
  if not image_path.is_file():
    raise FileNotFoundError(f'Image file not found: {image_path}')

  run_infer_cli(image_path, model_path, args.output, args.device)


if __name__ == '__main__':
  main()
