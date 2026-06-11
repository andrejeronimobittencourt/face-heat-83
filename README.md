# FaceHeat78

Heatmap-based **78 facial landmark** detection with a stacked hourglass network (TensorFlow/Keras).

![Inference example](assets/demo.png)

*Demo based on [Angelina Jolie (48462664366) (cropped)](https://commons.wikimedia.org/wiki/File:Angelina_Jolie_(48462664366)_(cropped).jpg) by Gage Skidmore from Peoria, AZ, United States of America ([CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0), via Wikimedia Commons). Modified: resized to 224×224 with model landmarks and heatmap overlay. `assets/demo.png` is licensed under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0). Example output from a model trained on ~70,000 labeled face images.*

## Layout

```
├── faceheat78/           # Core library
│   ├── config.py         # Paths, training and decode defaults
│   ├── decode/           # Heatmap blob clean + soft-argmax
│   ├── io/               # Image loading and coordinate scaling
│   ├── viz/              # Inference figures
│   ├── data/             # Training data generator (Python package)
│   ├── models/           # Hourglass + distiller (Python package)
│   └── inference/        # Single-image pipeline
├── assets/
├── models/               # Saved .keras checkpoints
├── data/                 # keypoints.csv + images/
├── infer_image.py
├── train.py
├── distill.py
└── pyproject.toml
```

**Not included in the repo:** training images, `keypoints.csv`, or trained weights.

## Install

Requires **Linux or WSL** for GPU (CUDA libraries installed via pip). Native Windows Python is CPU-only for recent TensorFlow.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
# or: pip install -r requirements.txt
```

## Training data

Place your dataset under `data/` (or pass custom paths with `--csv` and `--image-dir`).

```
data/
├── keypoints.csv
└── images/
    ├── 00000.png
    ├── 00001.png
    └── ...
```

### `keypoints.csv`

One row per face. Columns:

| Column | Description |
|--------|-------------|
| `Image` | Path or filename of the image (basename is resolved under `data/images/`) |
| `x_<id>`, `y_<id>` | **78 landmarks**, coordinates normalized to **0–1** relative to image width/height |

Example header (truncated):

```csv
Image,x_33,y_33,x_7,y_7,x_163,y_163,...
images/00000.png,0.32,0.47,0.33,0.48,...
```

The loader stretch-resizes each image to **224×224** (same as inference) and builds **56×56** Gaussian heatmap targets from the normalized keypoints.

If `Image` is an absolute path and the file is not found under `data/images/`, the loader falls back to opening `Image` directly.

### Custom paths

```bash
python train.py --csv /path/to/keypoints.csv --image-dir /path/to/images
```

## Train

```bash
python train.py
python train.py --epochs 50 --output models/stacked_hourglass.keras
```

## Distill

```bash
python distill.py
python distill.py --teacher models/stacked_hourglass.keras --output models/hourglass_student.keras
```

## Inference

```bash
python infer_image.py --image path/to/photo.jpg --model models/stacked_hourglass.keras
python infer_image.py --image path/to/photo.jpg --model path/to/model.keras --output out.png
```

Stretch-resizes to 224×224 and shows landmarks beside the merged activation heatmaps.
Use `--output` to save instead of opening a window.

## Checkpoints

| File | Produced by | Used by |
|------|-------------|---------|
| `stacked_hourglass.keras` | `train.py` | `infer_image.py`, `distill.py` (teacher) |
| `hourglass_student.keras` | `distill.py` | `infer_image.py` (optional) |
