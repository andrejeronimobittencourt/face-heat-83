#!/usr/bin/env python3
"""Train the 2-stack hourglass teacher."""

import argparse
from pathlib import Path

import pandas as pd
from keras.callbacks import ModelCheckpoint, ReduceLROnPlateau  # type: ignore
from keras.models import load_model  # type: ignore
from keras.optimizers import Adam  # type: ignore
from sklearn.model_selection import train_test_split

from faceheat78.config import HEATMAP_SIZE, INPUT_SIZE, NUM_KEYPOINTS, Paths, TrainingConfig
from faceheat78.data.generator import KeypointDataGenerator
from faceheat78.models.hourglass import build_hourglass


def parse_args():
  paths = Paths()
  cfg = TrainingConfig()
  parser = argparse.ArgumentParser(description='Train the 2-stack hourglass teacher.')
  parser.add_argument('--csv', default=str(paths.csv), help='Path to keypoints CSV.')
  parser.add_argument('--image-dir', default=str(paths.image_dir), help='Training image directory.')
  parser.add_argument('--output', default=str(paths.stacked_hourglass), help='Model save path.')
  parser.add_argument('--epochs', type=int, default=cfg.epochs)
  parser.add_argument('--batch-size', type=int, default=cfg.batch_size)
  parser.add_argument('--validation-split', type=float, default=cfg.validation_split)
  return parser.parse_args()


def main():
  args = parse_args()
  cfg = TrainingConfig()
  output_path = Path(args.output)

  df = pd.read_csv(args.csv)
  train_df, val_df = train_test_split(
    df,
    test_size=args.validation_split,
    random_state=42,
  )
  print(f'Training: {len(train_df)} samples, Validation: {len(val_df)} samples')

  train_gen = KeypointDataGenerator(
    train_df,
    args.batch_size,
    INPUT_SIZE,
    HEATMAP_SIZE,
    NUM_KEYPOINTS,
    cfg.sigma,
    image_dir=args.image_dir,
  )
  val_gen = KeypointDataGenerator(
    val_df,
    args.batch_size,
    INPUT_SIZE,
    HEATMAP_SIZE,
    NUM_KEYPOINTS,
    cfg.sigma,
    image_dir=args.image_dir,
  )

  if output_path.exists():
    model = load_model(args.output)
  else:
    model = build_hourglass(
      stacks=cfg.teacher_stacks,
      filters=cfg.hourglass_filters,
      depth=cfg.hourglass_depth,
    )

  model.compile(optimizer=Adam(cfg.learning_rate), loss='mean_squared_error')
  model.summary()

  callbacks = [
    ModelCheckpoint(args.output, monitor='val_loss', save_best_only=True, verbose=1),
    ReduceLROnPlateau(
      monitor='val_loss',
      factor=0.2,
      patience=5,
      min_lr=1e-6,
      verbose=1,
    ),
  ]

  model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=args.epochs,
    callbacks=callbacks,
  )
  print('Training complete.')


if __name__ == '__main__':
  main()
