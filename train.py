#!/usr/bin/env python3
"""Train the stacked hourglass."""

import argparse
from pathlib import Path

import torch

from faceheat83.config import Paths, TrainingConfig
from faceheat83.data.csv_format import load_keypoint_csv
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


def parse_args():
  paths = Paths()
  cfg = TrainingConfig()
  parser = argparse.ArgumentParser(description='Train the stacked hourglass teacher.')
  parser.add_argument('--csv', default=str(paths.csv), help='Path to keypoints CSV.')
  parser.add_argument('--image-dir', default=str(paths.image_dir), help='Training image directory.')
  parser.add_argument(
    '--output',
    default=None,
    help='Model save path (default: stacked_hourglass.pt, or '
    'stacked_hourglass_depth.pt with --depth).',
  )
  parser.add_argument('--epochs', type=int, default=cfg.epochs)
  parser.add_argument('--batch-size', type=int, default=cfg.batch_size)
  parser.add_argument('--validation-split', type=float, default=cfg.validation_split)
  parser.add_argument('--filters', type=int, default=DEFAULT_FILTERS, help='Hourglass width.')
  parser.add_argument('--stacks', type=int, default=cfg.teacher_stacks)
  parser.add_argument('--sigma', type=float, default=cfg.sigma, help='Heatmap Gaussian sigma (cells).')
  parser.add_argument(
    '--depth',
    action='store_true',
    help='Train a dense depth map from data/depth_maps/*.npy.',
  )
  parser.add_argument(
    '--depth-maps',
    default=None,
    help='Dense depth maps directory (default: data/depth_maps).',
  )
  parser.add_argument('--lr', type=float, default=cfg.learning_rate)
  parser.add_argument('--min-lr', type=float, default=cfg.min_learning_rate)
  parser.add_argument(
    '--lr-schedule',
    default=cfg.lr_schedule,
    choices=LR_SCHEDULES,
    help='cosine = anneal --lr to --min-lr over --epochs; plateau = reduce on val loss plateau.',
  )
  parser.add_argument('--plateau-factor', type=float, default=cfg.plateau_factor)
  parser.add_argument('--plateau-patience', type=int, default=cfg.plateau_patience)
  parser.add_argument(
    '--min-points',
    type=int,
    default=1,
    help='Skip CSV rows with fewer labeled points.',
  )
  parser.add_argument('--no-aug', action='store_true', help='Disable all augmentation.')
  parser.add_argument('--no-flip', action='store_true', help='Disable horizontal flip only.')
  parser.add_argument(
    '--flip-tolerance',
    type=float,
    default=cfg.flip_tolerance,
    help='Max mirror-pair residual (normalized) before refusing flip augmentation.',
  )
  parser.add_argument('--no-amp', action='store_true', help='Disable mixed precision on CUDA.')
  parser.add_argument('--workers', type=int, default=cfg.workers)
  parser.add_argument('--seed', type=int, default=cfg.seed)
  parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
  parser.add_argument(
    '--fresh',
    action='store_true',
    help='Ignore existing checkpoints at --output and train from scratch.',
  )
  return parser.parse_args()


def main():
  args = parse_args()
  paths = Paths()
  if args.output is None:
    args.output = (
      str(paths.stacked_hourglass_depth) if args.depth else str(paths.stacked_hourglass)
    )
  output_path = Path(args.output)
  device = resolve_device(args.device)
  seed_everything(args.seed)

  records = load_keypoint_csv(
    args.csv,
    min_points=args.min_points,
  )
  depth_maps_dir = Path(args.depth_maps) if args.depth_maps else paths.depth_maps_dir
  if args.depth:
    from faceheat83.data.csv_format import depth_map_path

    before = len(records)
    records = [
      record for record in records
      if depth_map_path(depth_maps_dir, record.image).is_file()
    ]
    print(f'Depth maps: {len(records)}/{before} rows have {depth_maps_dir}/<stem>.npy')
    if not records:
      raise SystemExit(f'No depth maps under {depth_maps_dir}')
  flip = not args.no_aug and not args.no_flip
  if flip:
    check_flip_map(records, args.flip_tolerance)
  train_records, val_records = split_records(records, args.validation_split, args.seed)
  print(f'Training: {len(train_records)} samples, Validation: {len(val_records)} samples')
  train_loader, val_loader = build_loaders(
    train_records,
    val_records,
    Path(args.image_dir),
    args.sigma,
    args.batch_size,
    args.workers,
    augment=not args.no_aug,
    flip=flip,
    seed=args.seed,
    device=device,
    with_depth=args.depth,
    depth_maps_dir=depth_maps_dir if args.depth else None,
  )

  model = build_hourglass(
    NUM_KEYPOINTS,
    args.stacks,
    args.filters,
    with_depth=args.depth,
  ).to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
  scheduler = build_scheduler(
    optimizer,
    args.lr_schedule,
    args.epochs,
    args.min_lr,
    args.plateau_factor,
    args.plateau_patience,
  )
  use_amp = device.type == 'cuda' and not args.no_amp
  scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
  meta = checkpoint_meta(
    stacks=args.stacks,
    filters=args.filters,
    sigma=args.sigma,
    lr_schedule=args.lr_schedule,
    with_depth=args.depth,
  )

  start_epoch, best_val_loss = 1, float('inf')
  state = read_resume_state(output_path, meta, device, args.fresh)
  if state is not None:
    start_epoch, best_val_loss = restore_state(
      state, model, optimizer, scheduler, scaler, args.epochs,
    )
    print(
      f'Resuming at epoch {start_epoch} (best val={best_val_loss:.6f}, '
      f'lr={optimizer.param_groups[0]["lr"]:.2e})'
    )

  params = sum(p.numel() for p in model.parameters())
  print(
    f'filters={args.filters} stacks={args.stacks} params={params:,} '
    f'K={NUM_KEYPOINTS} depth={args.depth} amp={use_amp} batch={args.batch_size} '
    f'lr={args.lr:.0e}→{args.min_lr:.0e} ({args.lr_schedule})'
  )

  criterion = torch.nn.MSELoss()

  def loss_fn(images, targets):
    output = model(images)
    if not args.depth:
      return criterion(output, targets)
    heatmaps, depth_maps = targets
    heat_pred, depth_pred = output
    heat_loss = criterion(heat_pred, heatmaps)
    known = torch.isfinite(depth_maps)
    depth_target = torch.where(known, depth_maps, torch.zeros_like(depth_maps))
    squared = (depth_pred.float() - depth_target) ** 2
    depth_loss = (squared * known).sum() / known.sum().clamp_min(1e-6)
    return heat_loss + depth_loss

  fit(
    module=model,
    weights=model,
    train_loss=loss_fn,
    val_loss=loss_fn,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=optimizer,
    scheduler=scheduler,
    scaler=scaler,
    device=device,
    use_amp=use_amp,
    epochs=args.epochs,
    start_epoch=start_epoch,
    best_val_loss=best_val_loss,
    output_path=output_path,
    meta=meta,
  )

  if not output_path.is_file():
    raise RuntimeError(f'No best checkpoint written to {output_path}')
  best = load_model(output_path, device)
  error = evaluate_point_error(best.model, val_loader, device, args.sigma)
  print(
    f'Validation point error (best checkpoint): NME={error.nme:.6f} '
    f'(image-diagonal), mean={error.mean_px:.2f}px at 224'
  )
  print(f'Training complete → {output_path}')


if __name__ == '__main__':
  main()
