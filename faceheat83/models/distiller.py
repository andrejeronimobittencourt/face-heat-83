"""Knowledge distillation: train a student hourglass against labels and a frozen teacher."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Distiller(nn.Module):
  """Student + frozen teacher with a blended heatmap loss.

  ``loss = alpha * MSE(student, labels) + (1 - alpha) * MSE(student, teacher)``.
  ``alpha = 1`` trains on labels only (student warm-up). Only the student has
  trainable parameters; the teacher always runs in eval mode without gradients.
  """

  def __init__(self, student: nn.Module, teacher: nn.Module, alpha: float = 0.5) -> None:
    super().__init__()
    if not 0.0 <= alpha <= 1.0:
      raise ValueError(f'alpha must be in [0, 1], got {alpha}')
    self.student = student
    self.teacher = teacher
    self.alpha = float(alpha)
    self.teacher.eval()
    for parameter in self.teacher.parameters():
      parameter.requires_grad_(False)

  def train(self, mode: bool = True) -> 'Distiller':
    """Switch the student only; the teacher stays in eval mode."""
    self.training = mode
    self.student.train(mode)
    self.teacher.eval()
    return self

  def forward(self, images: torch.Tensor) -> torch.Tensor:
    """Student heatmaps (what the saved checkpoint will predict)."""
    return self.student(images)

  def loss(self, images: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Blended label / teacher loss for one batch."""
    predictions = self.student(images)
    student_loss = F.mse_loss(predictions, targets)
    if self.alpha >= 1.0:
      return student_loss
    with torch.no_grad():
      teacher_predictions = self.teacher(images)
    distill_loss = F.mse_loss(predictions, teacher_predictions.to(predictions.dtype))
    return self.alpha * student_loss + (1.0 - self.alpha) * distill_loss
