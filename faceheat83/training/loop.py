"""Training loop shared by ``train.py`` and ``distill.py``."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from faceheat83.config import INPUT_SIZE, DecodeParams
from faceheat83.data.csv_format import KeypointRecord
from faceheat83.data.dataset import KeypointHeatmapDataset, seed_worker
from faceheat83.decode.heatmaps import decode_heatmaps
from faceheat83.schema import validate_flip_map
from faceheat83.training.checkpoints import last_checkpoint_path, save_checkpoint

# Pull the running loss to the host every N batches (avoids a CUDA sync per step).
LOG_EVERY = 50
LR_SCHEDULES: tuple[str, ...] = ('cosine', 'plateau')

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
Scheduler = torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau


def resolve_device(choice: str) -> torch.device:
  """``auto`` → CUDA when available, else CPU. ``cuda`` fails loudly if unavailable."""
  if choice == 'cpu':
    return torch.device('cpu')
  if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f'Device: cuda ({torch.cuda.get_device_name(0)})')
    return device
  if choice == 'cuda':
    raise RuntimeError('--device cuda requested but torch.cuda.is_available() is False')
  print('Device: cpu (CUDA not available)')
  return torch.device('cpu')


def seed_everything(seed: int) -> None:
  """Seed torch (CPU + CUDA) for reproducible initialization and shuffling."""
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


def split_records(
  records: list[KeypointRecord],
  validation_split: float,
  seed: int,
) -> tuple[list[KeypointRecord], list[KeypointRecord]]:
  """Deterministic shuffled train / validation split.

  Raises:
    ValueError: Split outside ``(0, 1)`` or too few records for both sides.
  """
  if not 0.0 < validation_split < 1.0:
    raise ValueError(f'validation split must be in (0, 1), got {validation_split}')
  order = np.random.default_rng(seed).permutation(len(records))
  val_count = int(round(len(records) * validation_split))
  if val_count < 1 or val_count >= len(records):
    raise ValueError(
      f'{len(records)} records cannot be split {1 - validation_split:.2f}/{validation_split:.2f}'
    )
  val = [records[i] for i in order[:val_count]]
  train = [records[i] for i in order[val_count:]]
  return train, val


def check_flip_map(
  records: list[KeypointRecord],
  tolerance: float,
  sample_size: int = 5000,
) -> None:
  """Validate the schema mirror pairs against the dataset before flip augmentation."""
  rng = np.random.default_rng(0)
  pick = rng.choice(len(records), size=min(sample_size, len(records)), replace=False)
  points = np.stack([records[int(i)].points for i in pick])
  worst = validate_flip_map(points, INPUT_SIZE[0], max_residual=tolerance)
  print(f'Flip map OK: worst mirror residual {worst * INPUT_SIZE[0]:.2f}px')


def build_loaders(
  train_records: list[KeypointRecord],
  val_records: list[KeypointRecord],
  image_dir: Path,
  sigma: float,
  batch_size: int,
  workers: int,
  augment: bool,
  flip: bool,
  seed: int,
  device: torch.device,
) -> tuple[DataLoader, DataLoader]:
  """Augmented, shuffled train loader + deterministic validation loader."""
  train_ds = KeypointHeatmapDataset(
    train_records,
    image_dir,
    sigma,
    augment=augment,
    flip=flip,
    seed=seed,
  )
  val_ds = KeypointHeatmapDataset(val_records, image_dir, sigma, augment=False, seed=seed + 1)
  common = {
    'batch_size': batch_size,
    'num_workers': workers,
    'pin_memory': device.type == 'cuda',
    'persistent_workers': workers > 0,
    'worker_init_fn': seed_worker,
  }
  return (
    DataLoader(train_ds, shuffle=True, **common),
    DataLoader(val_ds, shuffle=False, **common),
  )


def build_scheduler(
  optimizer: torch.optim.Optimizer,
  schedule: str,
  epochs: int,
  min_lr: float,
  plateau_factor: float,
  plateau_patience: int,
) -> Scheduler:
  """Per-epoch LR schedule: cosine anneal to ``min_lr`` or reduce-on-plateau."""
  if schedule == 'cosine':
    return torch.optim.lr_scheduler.CosineAnnealingLR(
      optimizer,
      T_max=max(1, epochs),
      eta_min=min_lr,
    )
  if schedule == 'plateau':
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer,
      mode='min',
      factor=plateau_factor,
      patience=plateau_patience,
      min_lr=min_lr,
    )
  raise ValueError(f'Unknown LR schedule {schedule!r}; expected one of {LR_SCHEDULES}')


def step_scheduler(scheduler: Scheduler, val_loss: float) -> None:
  """Advance the schedule one epoch (plateau needs the validation loss)."""
  if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
    scheduler.step(val_loss)
  else:
    scheduler.step()


def run_epoch(
  module: nn.Module,
  loader: DataLoader,
  loss_fn: LossFn,
  device: torch.device,
  use_amp: bool,
  desc: str,
  optimizer: torch.optim.Optimizer | None = None,
  scaler: torch.amp.GradScaler | None = None,
) -> float:
  """One pass over ``loader``; trains when ``optimizer`` is given. Returns mean loss."""
  training = optimizer is not None
  module.train(training)
  total = torch.zeros((), device=device)
  count = 0
  window = torch.zeros((), device=device)
  window_steps = 0
  bar = tqdm(loader, desc=desc, leave=False, unit='batch', dynamic_ncols=True)
  with torch.set_grad_enabled(training):
    for step, (images, targets) in enumerate(bar, start=1):
      images = images.to(device, non_blocking=True)
      targets = targets.to(device, non_blocking=True)
      with torch.autocast(device.type, enabled=use_amp):
        loss = loss_fn(images, targets)
      if training:
        if not torch.isfinite(loss):
          raise RuntimeError(f'Non-finite training loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
      detached = loss.detach()
      total = total + detached * images.shape[0]
      count += images.shape[0]
      window = window + detached
      window_steps += 1
      if step % LOG_EVERY == 0 or step == len(loader):
        bar.set_postfix(loss=f'{(window / max(1, window_steps)).item():.5f}')
        window = torch.zeros((), device=device)
        window_steps = 0
  return float((total / max(1, count)).item())


@dataclass(frozen=True)
class PointError:
  """Validation point error of decoded predictions vs labels."""

  nme: float
  mean_px: float


@torch.no_grad()
def evaluate_point_error(
  model: nn.Module,
  loader: DataLoader,
  device: torch.device,
  sigma: float,
) -> PointError:
  """Mean point error over every labeled point in ``loader``.

  Both labels and predictions go through the sub-pixel decoder (target heatmaps
  decode back to the label within ~0.03 px at 224). ``nme`` is normalized by the
  image diagonal; ``mean_px`` is in input pixels.
  """
  model.eval()
  params = DecodeParams(sigma=sigma)
  distances: list[np.ndarray] = []
  for images, targets in loader:
    predictions = model(images.to(device, non_blocking=True)).float().cpu().numpy()
    targets_np = targets.numpy()
    for sample in range(predictions.shape[0]):
      truth, _ = decode_heatmaps(targets_np[sample], params)
      guess, _ = decode_heatmaps(predictions[sample], params)
      valid = np.isfinite(truth[:, 0]) & np.isfinite(guess[:, 0])
      distances.append(np.linalg.norm(truth[valid] - guess[valid], axis=1))
  flat = np.concatenate(distances) if distances else np.empty(0)
  if flat.size == 0:
    return PointError(nme=float('nan'), mean_px=float('nan'))
  return PointError(
    nme=float(np.mean(flat) / np.sqrt(2.0)),
    mean_px=float(np.mean(flat) * INPUT_SIZE[0]),
  )


@dataclass
class FitResult:
  """Outcome of ``fit``: best validation loss seen (including earlier phases)."""

  best_val_loss: float
  improved: bool


def fit(
  *,
  module: nn.Module,
  weights: nn.Module,
  train_loss: LossFn,
  val_loss: LossFn,
  train_loader: DataLoader,
  val_loader: DataLoader,
  optimizer: torch.optim.Optimizer,
  scheduler: Scheduler,
  scaler: torch.amp.GradScaler,
  device: torch.device,
  use_amp: bool,
  epochs: int,
  start_epoch: int,
  best_val_loss: float,
  output_path: Path,
  meta: dict[str, object],
  extra_state: dict[str, object] | None = None,
  label: str = 'train',
) -> FitResult:
  """Train ``module`` for ``start_epoch..epochs``; checkpoint ``weights``.

  ``module`` is what runs (the model, or a ``Distiller``); ``weights`` is what
  gets saved (the model, or the distiller's student). The best checkpoint is
  written when validation loss improves; the ``.last`` state every epoch.
  """
  last_path = last_checkpoint_path(output_path)
  improved = False
  for epoch in range(start_epoch, epochs + 1):
    started = time.perf_counter()
    train_value = run_epoch(
      module,
      train_loader,
      train_loss,
      device,
      use_amp,
      f'{label} {epoch}/{epochs}',
      optimizer=optimizer,
      scaler=scaler,
    )
    val_value = run_epoch(
      module,
      val_loader,
      val_loss,
      device,
      use_amp,
      f'{label} {epoch}/{epochs} val',
    )
    step_scheduler(scheduler, val_value)
    tqdm.write(
      f'{label} {epoch:03d}/{epochs}  train={train_value:.6f}  val={val_value:.6f}  '
      f'lr={optimizer.param_groups[0]["lr"]:.2e}  {time.perf_counter() - started:.1f}s'
    )
    if val_value < best_val_loss:
      best_val_loss = val_value
      improved = True
      save_checkpoint(
        output_path,
        {**meta, 'model': weights.state_dict(), 'epoch': epoch, 'val_loss': val_value},
      )
      tqdm.write(f'  saved best → {output_path}')
    save_checkpoint(
      last_path,
      {
        **meta,
        **(extra_state or {}),
        'model': weights.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'scaler': scaler.state_dict(),
        'epoch': epoch,
        'best_val_loss': best_val_loss,
      },
    )
  return FitResult(best_val_loss=best_val_loss, improved=improved)


def restore_state(
  state: dict,
  weights: nn.Module,
  optimizer: torch.optim.Optimizer,
  scheduler: Scheduler,
  scaler: torch.amp.GradScaler,
  epochs: int,
) -> tuple[int, float]:
  """Load a ``.last`` state; return ``(next_epoch, best_val_loss)``.

  Raises:
    RuntimeError: A cosine schedule planned for a different number of epochs.
      The restored schedule would ignore the new ``--epochs`` (and stays at the
      minimum LR once finished), so extending a cosine run needs ``--fresh``.
  """
  weights.load_state_dict(state['model'])
  optimizer.load_state_dict(state['optimizer'])
  scheduler.load_state_dict(state['scheduler'])
  scaler.load_state_dict(state['scaler'])
  if isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR):
    planned = int(scheduler.T_max)
    if planned != max(1, epochs):
      raise RuntimeError(
        f'The checkpoint\'s cosine LR schedule was planned for {planned} epochs, '
        f'but --epochs is {epochs}. Resume with --epochs {planned}, or pass --fresh '
        'to restart with a new schedule.'
      )
  return int(state['epoch']) + 1, float(state['best_val_loss'])
