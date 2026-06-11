#!/usr/bin/env python3
"""Distill a 1-stack student hourglass from the teacher."""

import argparse
from pathlib import Path

import pandas as pd
from keras.callbacks import ReduceLROnPlateau  # type: ignore
from keras.losses import MeanSquaredError as MSELoss  # type: ignore
from keras.metrics import MeanSquaredError as MSEMetric  # type: ignore
from keras.models import load_model  # type: ignore
from keras.optimizers import Adam  # type: ignore
from sklearn.model_selection import train_test_split

from faceheat78.config import HEATMAP_SIZE, INPUT_SIZE, NUM_KEYPOINTS, Paths, TrainingConfig
from faceheat78.data.generator import KeypointDataGenerator
from faceheat78.models.distiller import Distiller, StudentModelCheckpoint
from faceheat78.models.hourglass import build_hourglass


def parse_args():
  paths = Paths()
  cfg = TrainingConfig()
  parser = argparse.ArgumentParser(description='Distill a 1-stack student hourglass.')
  parser.add_argument('--csv', default=str(paths.csv), help='Path to keypoints CSV.')
  parser.add_argument('--image-dir', default=str(paths.image_dir), help='Training image directory.')
  parser.add_argument('--teacher', default=str(paths.stacked_hourglass), help='Teacher model path.')
  parser.add_argument('--output', default=str(paths.hourglass_student), help='Student model save path.')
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

  teacher = load_model(args.teacher)
  teacher.trainable = False
  teacher.summary()

  if output_path.exists():
    print('Loading existing student model...')
    student = load_model(args.output)
  else:
    print('Building new student model...')
    student = build_hourglass(
      stacks=cfg.student_stacks,
      filters=cfg.hourglass_filters,
      depth=cfg.hourglass_depth,
    )
    student.compile(
      optimizer=Adam(cfg.learning_rate),
      loss=MSELoss(),
      metrics=[MSEMetric(name='mse')],
    )
    student.fit(train_gen, validation_data=val_gen, epochs=args.epochs)

  distiller = Distiller(student=student, teacher=teacher, alpha=0.5)
  distiller.compile(
    optimizer=Adam(cfg.learning_rate),
    student_loss_fn=MSELoss(),
    distill_loss_fn=MSELoss(),
    metrics=[MSEMetric(name='mse')],
  )

  callbacks = [
    ReduceLROnPlateau(
      monitor='val_loss',
      factor=0.5,
      patience=3,
      min_lr=1e-6,
      verbose=1,
    ),
    StudentModelCheckpoint(args.output, monitor='val_loss', verbose=1),
  ]

  distiller.fit(
    train_gen,
    validation_data=val_gen,
    epochs=args.epochs,
    callbacks=callbacks,
  )
  print('Best student model saved to:', args.output)


if __name__ == '__main__':
  main()
