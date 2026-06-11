"""Knowledge distillation wrapper and student checkpoint callback."""

import numpy as np
import tensorflow as tf
from keras.callbacks import Callback  # type: ignore
from keras.models import Model  # type: ignore


class Distiller(Model):
  """Train a student hourglass against ground truth and a frozen teacher."""

  def __init__(self, student, teacher, alpha: float = 0.5):
    super().__init__()
    self.student = student
    self.teacher = teacher
    self.alpha = alpha

  def compile(self, optimizer, student_loss_fn, distill_loss_fn, metrics=None):
    super().compile(optimizer=optimizer, metrics=metrics)
    self.student_loss_fn = student_loss_fn
    self.distill_loss_fn = distill_loss_fn

  def train_step(self, data):
    inputs, targets = data
    teacher_preds = self.teacher(inputs, training=False)

    with tf.GradientTape() as tape:
      student_preds = self.student(inputs, training=True)
      student_loss = self.student_loss_fn(targets, student_preds)
      distill_loss = self.distill_loss_fn(teacher_preds, student_preds)
      loss = self.alpha * student_loss + (1 - self.alpha) * distill_loss

    grads = tape.gradient(loss, self.student.trainable_variables)
    self.optimizer.apply_gradients(
      [(g, v) for g, v in zip(grads, self.student.trainable_variables) if g is not None],
    )

    for metric in self.metrics:
      metric.update_state(targets, student_preds)

    results = {metric.name: metric.result() for metric in self.metrics}
    results.update(
      {
        'loss': loss,
        'student_loss': student_loss,
        'distill_loss': distill_loss,
      },
    )
    return results

  def test_step(self, data):
    inputs, targets = data
    student_preds = self.student(inputs, training=False)
    student_loss = self.student_loss_fn(targets, student_preds)

    for metric in self.metrics:
      metric.update_state(targets, student_preds)

    results = {metric.name: metric.result() for metric in self.metrics}
    results.update({'loss': student_loss, 'student_loss': student_loss})
    return results


class StudentModelCheckpoint(Callback):
  """Save only the student weights when validation loss improves."""

  def __init__(self, filepath, monitor: str = 'val_loss', verbose: int = 1):
    super().__init__()
    self.filepath = filepath
    self.monitor = monitor
    self.verbose = verbose
    self.best = np.inf

  def on_epoch_end(self, epoch, logs=None):
    if logs is None:
      return
    current = logs.get(self.monitor)
    if current is None or current >= self.best:
      return

    if self.verbose:
      print(
        f'\nEpoch {epoch + 1}: {self.monitor} improved '
        f'from {self.best:.4f} to {current:.4f}, '
        f'saving student model to {self.filepath}',
      )
    self.best = current
    self.model.student.save(self.filepath)
