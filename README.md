# Body Region Blur

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/body-region-blur/blob/main/body_region_blur_colab.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/Code%20License-MIT-green)

Selective, configurable body-region blurring for fashion and product images
using semantic human parsing and OpenCV.

The tool detects selected semantic regions such as the face, hair, arms,
hands, legs, feet, and torso, then applies a smooth Gaussian blur while
preserving clothing and product details.

> **Before publishing:** replace `YOUR_GITHUB_USERNAME` in the Colab badge
> above with your actual GitHub username.

## What is included?

This intentionally small repository contains only:

- `body_region_blur.py` — standalone Python utility and command-line interface
- `body_region_blur_colab.ipynb` — ready-to-run Google Colab notebook
- `requirements.txt` — required Python packages
- `THIRD_PARTY_NOTICES.md` — upstream model and licensing information

## Features

- Select individual body regions to blur
- Preserve clothing and product details
- Resolution-independent blur strength
- Adjustable mask expansion and feathering
- Optional segmentation and mask visualization in Colab
- Works with CPU and automatically uses GPU when available
- Supports use as a Python function or command-line script

## Quickest way to try it

1. Open `body_region_blur_colab.ipynb`.
2. Click **Open in Colab**, or download the notebook and upload it to Colab.
3. Run all cells.
4. Upload an image.
5. Adjust the parameters.
6. Download the processed result.

The first run downloads the FASHN Human Parser model weights, approximately
244 MB, and caches them locally.

## Installation

```bash
pip install -r requirements.txt
```

## Command-line usage

```bash
python body_region_blur.py input.jpg output.jpg
```

Save the generated mask as well:

```bash
python body_region_blur.py input.jpg output.jpg \
  --mask-output mask.png
```

Customize the regions and blur:

```bash
python body_region_blur.py input.jpg output.jpg \
  --labels face hair arms hands legs feet torso \
  --blur 0.050 \
  --grow 0.003 \
  --feather 0.006 \
  --opacity 1.0
```

## Python usage

```python
from PIL import Image
from body_region_blur import blur_body_regions

image = Image.open("input.jpg")

result = blur_body_regions(
    image,
    labels=("face", "hair", "arms", "hands", "legs", "feet", "torso"),
    blur_sigma_ratio=0.050,
    mask_grow_ratio=0.003,
    feather_ratio=0.006,
    blur_opacity=1.0,
)

result.save("output.jpg", quality=95)
```

## Parameters

| Parameter | Description | Typical values |
|---|---|---|
| `labels` | Semantic body regions selected for blurring | `face`, `hair`, `arms`, `hands`, `legs`, `feet`, `torso` |
| `blur_sigma_ratio` | Blur strength relative to the shortest image dimension | `0.012` mild, `0.020` balanced, `0.050` strong |
| `mask_grow_ratio` | Expands the detected region to cover narrow visible edges | `0.003`–`0.012` |
| `feather_ratio` | Softens the transition between blurred and original pixels | `0.003`–`0.010` |
| `blur_opacity` | Controls the final blur blend | `0.0`–`1.0` |

## Supported semantic labels

The upstream parser currently exposes these labels:

```text
background, face, hair, top, dress, skirt, pants, belt, bag,
hat, scarf, glasses, arms, hands, legs, feet, torso, jewelry
```

Only include the labels you want to blur.

## Suggested presets

### Balanced

```python
labels = ("face", "arms", "hands", "legs", "feet", "torso")
blur_sigma_ratio = 0.020
mask_grow_ratio = 0.006
feather_ratio = 0.006
blur_opacity = 1.0
```

### Strong marketplace preset

```python
labels = ("face", "hair", "arms", "hands", "legs", "feet", "torso")
blur_sigma_ratio = 0.050
mask_grow_ratio = 0.003
feather_ratio = 0.006
blur_opacity = 1.0
```

## How it works

1. FASHN Human Parser assigns a semantic class to every image pixel.
2. The selected classes are combined into a binary mask.
3. Small mask holes are closed.
4. The mask is optionally expanded.
5. A Gaussian-blurred copy of the image is created.
6. A feathered mask blends the blurred regions into the original image.

## Important limitations

This project is **not** a nudity detector and does not guarantee marketplace,
legal, policy, or content-moderation compliance.

Detection quality may vary with mannequins, unusual poses, occlusion,
transparent materials, extreme lighting, cropped subjects, synthetic images,
or subjects that differ significantly from fashion photography.

Always inspect the processed result before publishing it in production.

## Upstream model and license

This project depends on
[FASHN Human Parser](https://github.com/fashn-AI/fashn-human-parser).

The upstream project states that its model inherits the NVIDIA Source Code
License for SegFormer. Model weights are not distributed in this repository
and are downloaded by the upstream package on first use.

The MIT license in this repository covers only the original wrapper,
documentation, and notebook code. Review
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and all upstream license
terms before use, particularly for commercial applications.

## Contributing

Small fixes, clearer documentation, additional presets, and tested examples
are welcome through issues and pull requests.
