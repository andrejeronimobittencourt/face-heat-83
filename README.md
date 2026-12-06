# FaceHeat83

Heatmap-based **83-point facial landmark** detection with a stacked hourglass network.

![Inference example](assets/demo.png)

*Demo based on [Angelina Jolie (48462664366) (cropped)](https://commons.wikimedia.org/wiki/File:Angelina_Jolie_(48462664366)_(cropped).jpg) by Gage Skidmore from Peoria, AZ, United States of America ([CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0), via Wikimedia Commons). Modified: model landmarks, heatmap overlay, and depth overlay, predicted on a square face crop and mapped back onto the full image. `assets/demo.png` is licensed under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0).*

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For GPU training, install the PyTorch build that matches your CUDA version first
([pytorch.org](https://pytorch.org/get-started/locally/)), then the command above.

## Data

```
data/
├── keypoints.csv
├── images/
│   ├── 00000.png
│   └── ...
└── depth_maps/          # only for --depth
    ├── 00000.npy
    └── ...
```

`--csv` and `--image-dir` override the default paths.

One face per image, cropped roughly square and centred, with a margin. Any resolution is resized to 224×224.

`keypoints.csv`, one row per image:

| Column | |
|--------|--|
| `Image` | Path, or the file name under the image directory |
| `x_000`, `y_000` … `x_082`, `y_082` | Landmarks in the order below, `pixel / width` and `pixel / height` |

Leave `x` and `y` empty when a point is missing.

```csv
Image,x_000,y_000,x_001,y_001,...,x_082,y_082
images/00000.png,0.4987,0.8714,0.3012,0.8402,...,0.6181,0.4127
```

Right and left are the subject's sides. The subject's right is on the left side of the image.

| Index | Region |
|-------|--------|
| 0–32 | Contour. 0 chin; 1–16 right jaw; 17–32 left jaw |
| 33–41 | Right brow |
| 42–50 | Left brow |
| 51–58 | Right eye: outer, upper outer, upper mid, upper inner, inner, lower inner, lower mid, lower outer |
| 59–66 | Left eye, same order |
| 67–74 | Inner mouth: right, upper right, upper mid, upper left, left, lower left, lower mid, lower right |
| 75–80 | Nose: bridge top, bridge mid, tip, base, right alar, left alar |
| 81–82 | Right iris, left iris |

```bash
python describe_schema.py
```

This prints each point's index, name, and mirror partner. `--json path` writes the same table to a file.

For `--depth`, one array per image, same file name as the image:

```
data/depth_maps/00000.npy
```

A 2D float array, `(height, width)`, of that same crop. Row 0 is the top of the image. A different size is resized with the image.

Each value is the depth of the surface nearest the camera, in the same unit as `x`: a fraction of the crop width. Negative is closer to the camera, positive is farther. Multiply by the crop width to get pixels. `0` is the depth of the center of the head.

The background is NaN. Only rows that have a `.npy` are used.

## Train

```bash
python train.py
python train.py --epochs 40 --output models/stacked_hourglass.pt
python train.py --csv /path/to/keypoints.csv --image-dir /path/to/images
python train.py --depth --fresh --output models/stacked_hourglass_depth.pt
```

Training resumes from `<output>.last.pt`. `--fresh` starts over. `python train.py --help` lists the other flags.

The weights are `models/stacked_hourglass.pt`. With `--depth` they are `models/stacked_hourglass_depth.pt`.
