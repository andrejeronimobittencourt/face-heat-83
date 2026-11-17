# FaceHeat83

Heatmap-based **83-point facial landmark** detection with a stacked hourglass network (PyTorch).

![Inference example](assets/demo.png)

*Demo based on [Angelina Jolie (48462664366) (cropped)](https://commons.wikimedia.org/wiki/File:Angelina_Jolie_(48462664366)_(cropped).jpg) by Gage Skidmore from Peoria, AZ, United States of America ([CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0), via Wikimedia Commons). Modified: model landmarks and heatmap overlay, predicted on a square face crop and mapped back onto the full image. `assets/demo.png` is licensed under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0).*

## Layout

```
├── faceheat83/           # Core library
├── assets/
├── models/               # Saved .pt checkpoints
├── data/                 # keypoints.csv + images/
├── train.py
├── distill.py
├── infer_image.py
├── describe_schema.py
└── pyproject.toml
```

**Not included:** training images, `keypoints.csv`, or trained weights. Bring your own dataset in the
format below.

## Install

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
# or: pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches your CUDA version first
([pytorch.org](https://pytorch.org/get-started/locally/)), then the command above.

## Training data

```
data/
├── keypoints.csv
└── images/
    ├── 00000.png
    ├── 00001.png
    └── ...
```

Custom paths: `--csv` and `--image-dir`.

### Images

One face per image, cropped roughly square and centred on the face with a margin around it. Any
resolution works (resized to 224×224). Use the same framing at inference as in training.

### `keypoints.csv`

One row per image:

| Column | Description |
|--------|-------------|
| `Image` | Absolute path, path relative to the image directory, or basename under it |
| `x_000`, `y_000` … `x_082`, `y_082` | 83 landmarks in schema order, normalized to the image |

Coordinates are `pixel / width` and `pixel / height` (pixel centres on integers: top-left centre is
`(0, 0)`, so column 112 of a 224-wide image is `x = 0.5`). Leave both cells empty (or `nan`) when a
point is missing. Extra columns are ignored.

```csv
Image,x_000,y_000,x_001,y_001,...,x_082,y_082
images/00000.png,0.4987,0.8714,0.3012,0.8402,...,0.6181,0.4127
```

`--min-points N` skips rows with fewer than `N` labeled points.

### Landmark schema

"Right" / "left" are the **subject's** sides (subject's right eye is image-left in a non-mirrored
photo). Left-side groups use the same point order as the matching right-side group.

| Index | Region | Points |
|-------|--------|--------|
| 0–32 | `contour` | 0 = chin centre; 1–16 up the image-left jaw; 17–32 up the image-right jaw |
| 33–41 | `brow_right` | Right eyebrow (9) |
| 42–50 | `brow_left` | Left eyebrow (9) |
| 51–58 | `eye_right` | Outer, upper outer, upper mid, upper inner, inner, lower inner, lower mid, lower outer |
| 59–66 | `eye_left` | Same order as 51–58 |
| 67–74 | `mouth_inner` | Aperture ring: right, upper right, upper mid, upper left, left, lower left, lower mid, lower right |
| 75–80 | `nose` | Bridge top, bridge mid, tip, base, right alar, left alar |
| 81–82 | `iris` | Right iris, left iris |

```bash
python describe_schema.py                      # index, name, region, mirror partner
python describe_schema.py --json schema.json
```

## Train

```bash
python train.py
python train.py --epochs 40 --output models/stacked_hourglass.pt
python train.py --csv /path/to/keypoints.csv --image-dir /path/to/images
```

Training resumes from `<output>.last.pt`; pass `--fresh` to start over.
Run `python train.py --help` for optional flags.

## Distill

```bash
python distill.py
python distill.py --teacher models/stacked_hourglass.pt --output models/hourglass_student.pt
```

## Inference

```bash
python infer_image.py --image path/to/face.jpg --model models/stacked_hourglass.pt
python infer_image.py --image path/to/face.jpg --model path/to/model.pt --output out.png
```

```python
from faceheat83 import POINT_NAMES, load_model_from_path, predict_on_image

model = load_model_from_path('models/stacked_hourglass.pt')
result = predict_on_image(model, 'face.jpg')
points = result['keypoints_original']   # (83, 2) pixels; NaN = not found
```

## Checkpoints

| File | From | Used by |
|------|------|---------|
| `stacked_hourglass.pt` | `train.py` | `infer_image.py`, `distill.py` |
| `hourglass_student.pt` | `distill.py` | `infer_image.py` |
| `*.last.pt` | `train.py` / `distill.py` | Resume |
