#!/usr/bin/env python3
"""Distill a smaller student hourglass from a trained teacher (resumes automatically).

Two phases, each with a fresh optimizer and LR schedule:

1. ``pretrain``: student on labels only (``--pretrain-epochs``, 0 to skip).
2. ``distill``: ``alpha * MSE(student, labels) + (1 - alpha) * MSE(student, teacher)``.

Validation loss is the student's label MSE in both phases, so the best
checkpoint is tracked across them.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from faceheat83.config import Paths, TrainingConfig
from faceheat83.data.csv_format import load_keypoint_csv
from faceheat83.models.distiller import Distiller
from faceheat83.models.hourglass import DEFAULT_FILTERS, build_hourglass
from faceheat83.schema import NUM_KEYPOINTS
from faceheat83.training.checkpoints import checkpoint_meta, load_model, read_resume_state
from faceheat83.training.loop import (
  LR_SCHEDULES,
  build_loaders,
  build_scheduler,
  check_flip_map,
  evaluate_point_error,
  fit,
  resolve_device,
  restore_state,
  seed_everything,
  split_records,
)

PHASES = ('pretrain', 'distill')


def parse_args():
  paths = Paths()
  cfg = TrainingConfig()
  parser = argparse.ArgumentParser(description='Distill a student hourglass from a teacher.')
  parser.add_argument('--csv', default=str(paths.csv), help='Path to keypoints CSV.')
  parser.add_argument('--image-dir', default=str(paths.image_dir), help='Training image directory.')
  parser.add_argument('--teacher', default=str(paths.stacked_hourglass), help='Teacher checkpoint.')
  parser.add_argument('--output', default=str(paths.hourglass_student), help='Student save path.')
  parser.add_argument('--epochs', type=int, default=cfg.epochs, help='Distillation epochs.')
  parser.add_argument(
    '--pretrain-epochs',
    type=int,
    default=None,
    help='Label-only student epochs before distillation (default: --epochs; 0 skips).',
  )
  parser.add_argument('--batch-size', type=int, default=cfg.batch_size)
  parser.add_argument('--validation-split', type=float, default=cfg.validation_split)
  parser.add_argument('--alpha', type=float, default=cfg.distill_alpha, help='Label loss weight.')
  parser.add_argument('--filters', type=int, default=DEFAULT_FILTERS, help='Student width.')
  parser.add_argument('--stacks', type=int, default=cfg.student_stacks, help='Student stacks.')
  parser.add_argument(
    '--sigma',
    type=float,
    default=None,
    help="Heatmap sigma (default: the teacher's; must match it).",
  )
  parser.add_argument('--lr', type=float, default=cfg.learning_rate)
  parser.add_argument('--min-lr', type=float, default=cfg.min_learning_rate)
  parser.add_argument('--lr-schedule', default=cfg.lr_schedule, choices=LR_SCHEDULES)
  parser.add_argument('--plateau-factor', type=float, default=cfg.distill_plateau_factor)
  parser.add_argument('--plateau-patience', type=int, default=cfg.distill_plateau_patience)
  parser.add_argument('--min-points', type=int, default=1)
  parser.add_argument('--no-aug', action='store_true')
  parser.add_argument('--no-flip', action='store_true')
  parser.add_argument('--flip-tolerance', type=float, default=cfg.flip_tolerance)
  parser.add_argument('--no-amp', action='store_true')
  parser.add_argument('--workers', type=int, default=cfg.workers)
  parser.add_argument('--seed', type=int, default=cfg.seed)
  parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
  parser.add_argument('--fresh', action='store_true', help='Ignore existing student checkpoints.')
  args = parser.parse_args()
  if args.pretrain_epochs is None:
    args.pretrain_epochs = args.epochs
  return args


def main():
  args = parse_args()
  output_path = Path(args.output)
  device = resolve_device(args.device)
  seed_everything(args.seed)

  teacher = load_model(args.teacher, device)
  sigma = teacher.sigma if args.sigma is None else args.sigma
  if abs(sigma - teacher.sigma) > 1e-9:
    raise ValueError(
      f'--sigma {sigma} differs from the teacher sigma {teacher.sigma}; '
      'teacher heatmaps would not match the label heatmaps.'
    )
  print(
    f'Teacher: {args.teacher} (stacks={teacher.meta.get("stacks")}, '
    f'sigma={teacher.sigma})'
  )

  records = load_keypoint_csv(args.csv, min_points=args.min_points)
  flip = not args.no_aug and not args.no_flip
  if flip:
    check_flip_map(records, args.flip_tolerance)
  train_records, val_records = split_records(records, args.validation_split, args.seed)
  print(f'Training: {len(train_records)} samples, Validation: {len(val_records)} samples')
  train_loader, val_loader = build_loaders(
    train_records,
    val_records,
    Path(args.image_dir),
    sigma,
    args.batch_size,
    args.workers,
    augment=not args.no_aug,
    flip=flip,
    seed=args.seed,
    device=device,
  )

  student = build_hourglass(NUM_KEYPOINTS, args.stacks, args.filters).to(device)
  distiller = Distiller(student=student, teacher=teacher.model, alpha=args.alpha)
  use_amp = device.type == 'cuda' and not args.no_amp
  meta = checkpoint_meta(
    stacks=args.stacks,
    filters=args.filters,
    sigma=sigma,
    lr_schedule=args.lr_schedule,
  )
  params = sum(p.numel() for p in student.parameters())
  print(
    f'Student: filters={args.filters} stacks={args.stacks} '
    f'params={params:,} alpha={args.alpha} amp={use_amp}'
  )

  state = read_resume_state(output_path, meta, device, args.fresh)
  resume_phase = str(state.get('phase', PHASES[0])) if state is not None else None
  best_val_loss = float('inf')

  def label_loss(images, targets):
    return F.mse_loss(student(images), targets)

  for phase, epochs, alpha in (
    ('pretrain', args.pretrain_epochs, 1.0),
    ('distill', args.epochs, args.alpha),
  ):
    if resume_phase is not None and PHASES.index(resume_phase) > PHASES.index(phase):
      continue
    if epochs <= 0:
      continue
    distiller.alpha = alpha
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)
    scheduler = build_scheduler(
      optimizer,
      args.lr_schedule,
      epochs,
      args.min_lr,
      args.plateau_factor,
      args.plateau_patience,
    )
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    start_epoch = 1
    if state is not None:
      if resume_phase == phase:
        start_epoch, best_val_loss = restore_state(
          state, student, optimizer, scheduler, scaler, epochs,
        )
        print(f'Resuming {phase} at epoch {start_epoch} (best val={best_val_loss:.6f})')
      else:
        student.load_state_dict(state['model'])
        best_val_loss = float(state['best_val_loss'])
      state = None
    print(f'Phase {phase}: {epochs} epochs, alpha={alpha}')
    result = fit(
      module=distiller,
      weights=student,
      train_loss=distiller.loss,
      val_loss=label_loss,
      train_loader=train_loader,
      val_loader=val_loader,
      optimizer=optimizer,
      scheduler=scheduler,
      scaler=scaler,
      device=device,
      use_amp=use_amp,
      epochs=epochs,
      start_epoch=start_epoch,
      best_val_loss=best_val_loss,
      output_path=output_path,
      meta=meta,
      extra_state={'phase': phase},
      label=phase,
    )
    best_val_loss = result.best_val_loss

  if not output_path.is_file():
    raise RuntimeError(f'No best student checkpoint written to {output_path}')
  best = load_model(output_path, device)
  error = evaluate_point_error(best.model, val_loader, device, sigma)
  print(
    f'Validation point error (best student): NME={error.nme:.6f} '
    f'(image-diagonal), mean={error.mean_px:.2f}px at 224'
  )
  print(f'Best student model saved to: {output_path}')


if __name__ == '__main__':
  main()
