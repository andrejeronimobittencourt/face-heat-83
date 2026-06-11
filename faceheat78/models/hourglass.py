"""Stacked hourglass network builder."""

from keras.layers import (  # type: ignore
  Add,
  BatchNormalization,
  Conv2D,
  Input,
  MaxPooling2D,
  ReLU,
  UpSampling2D,
)
from keras.models import Model  # type: ignore
from keras.utils import register_keras_serializable  # type: ignore

from faceheat78.config import INPUT_SIZE, NUM_KEYPOINTS


@register_keras_serializable(package='faceheat78')
def residual_block(x, filters: int):
  shortcut = x
  x = BatchNormalization()(x)
  x = ReLU()(x)
  x = Conv2D(filters // 2, 1, padding='same')(x)
  x = BatchNormalization()(x)
  x = ReLU()(x)
  x = Conv2D(filters // 2, 3, padding='same')(x)
  x = BatchNormalization()(x)
  x = ReLU()(x)
  x = Conv2D(filters, 1, padding='same')(x)
  if shortcut.shape[-1] != filters:
    shortcut = Conv2D(filters, 1, padding='same')(shortcut)
  return Add()([x, shortcut])


@register_keras_serializable(package='faceheat78')
def hourglass_module(x, depth: int, filters: int):
  up = residual_block(x, filters)
  down = MaxPooling2D(2)(x)
  down = residual_block(down, filters)
  if depth > 1:
    nested = hourglass_module(down, depth - 1, filters)
  else:
    nested = residual_block(down, filters)
  up_from_down = UpSampling2D(2)(residual_block(nested, filters))
  return Add()([up, up_from_down])


def build_hourglass(
  input_shape=(*INPUT_SIZE, 3),
  num_keypoints: int = NUM_KEYPOINTS,
  stacks: int = 2,
  filters: int = 32,
  depth: int = 3,
  name: str | None = None,
) -> Model:
  """Build a multi-stack hourglass that outputs (batch, 56, 56, K) heatmaps."""
  model_name = name or f'hourglass_{stacks}stack'
  inputs = Input(shape=input_shape)

  x = Conv2D(64, 7, strides=2, padding='same')(inputs)
  x = BatchNormalization()(x)
  x = ReLU()(x)
  x = residual_block(x, 128)
  x = MaxPooling2D(2)(x)
  x = residual_block(x, 128)
  x = residual_block(x, filters)

  previous = x
  output = None
  for stack_idx in range(stacks):
    hg = hourglass_module(previous, depth, filters)
    features = residual_block(hg, filters)
    features = Conv2D(filters, 1, padding='same')(features)
    features = BatchNormalization()(features)
    features = ReLU()(features)

    heatmaps = Conv2D(
      num_keypoints,
      1,
      padding='same',
      activation='linear',
      name=f'heatmap_stack{stack_idx + 1}',
    )(features)

    if stack_idx < stacks - 1:
      feature_feedback = Conv2D(filters, 1, padding='same')(features)
      heatmap_feedback = Conv2D(filters, 1, padding='same')(heatmaps)
      previous = Add()([previous, feature_feedback, heatmap_feedback])
    else:
      output = heatmaps

  return Model(inputs=inputs, outputs=output, name=model_name)
