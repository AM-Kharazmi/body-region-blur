"""
Selective body-region blurring for fashion and product images.

This module uses FASHN Human Parser to segment semantic body regions and
OpenCV to apply a configurable Gaussian blur only to selected regions.

It is not a nudity detector or a content-moderation guarantee.
Always review generated images before publishing them.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps
from fashn_human_parser import FashnHumanParser, LABELS_TO_IDS


DEFAULT_LABELS: tuple[str, ...] = (
    "face",
    "hair",
    "arms",
    "hands",
    "legs",
    "feet",
    "torso",
)

SUPPORTED_LABELS: tuple[str, ...] = tuple(LABELS_TO_IDS.keys())


@lru_cache(maxsize=1)
def get_parser() -> FashnHumanParser:
    """Load and cache one parser instance per Python process."""
    return FashnHumanParser()


def _odd_kernel_size(value: float, minimum: int = 3) -> int:
    """Convert a numeric value to a valid positive odd OpenCV kernel size."""
    size = max(minimum, int(round(value)))
    return size if size % 2 == 1 else size + 1


def _validate_parameters(
    labels: Sequence[str],
    blur_sigma_ratio: float,
    mask_grow_ratio: float,
    feather_ratio: float,
    blur_opacity: float,
) -> None:
    unknown_labels = [label for label in labels if label not in LABELS_TO_IDS]
    if unknown_labels:
        raise ValueError(
            f"Unknown labels: {unknown_labels}. "
            f"Supported labels: {sorted(SUPPORTED_LABELS)}"
        )

    if blur_sigma_ratio <= 0:
        raise ValueError("blur_sigma_ratio must be greater than 0.")

    if mask_grow_ratio < 0:
        raise ValueError("mask_grow_ratio cannot be negative.")

    if feather_ratio < 0:
        raise ValueError("feather_ratio cannot be negative.")

    if not 0.0 <= blur_opacity <= 1.0:
        raise ValueError("blur_opacity must be between 0.0 and 1.0.")


def blur_body_regions(
    image: Image.Image,
    labels: Sequence[str] = DEFAULT_LABELS,
    blur_sigma_ratio: float = 0.050,
    mask_grow_ratio: float = 0.003,
    feather_ratio: float = 0.006,
    blur_opacity: float = 1.0,
    return_debug: bool = False,
):
    """
    Blur selected semantic body regions in a PIL image.

    Args:
        image:
            Input PIL image.
        labels:
            Semantic regions to blur. Examples include ``face``, ``hair``,
            ``arms``, ``hands``, ``legs``, ``feet``, and ``torso``.
        blur_sigma_ratio:
            Gaussian blur strength relative to the shortest image dimension.
            Typical values: 0.012 for mild, 0.020 for balanced, and 0.050
            for a stronger marketplace-oriented preset.
        mask_grow_ratio:
            Expands the detected mask to reduce visible skin edges.
        feather_ratio:
            Softens the mask boundary to avoid a hard blur transition.
        blur_opacity:
            Blend strength from 0.0 to 1.0.
        return_debug:
            When true, also return the segmentation map, hard mask, and
            feathered mask.

    Returns:
        A processed PIL image. If ``return_debug`` is true, returns:
        ``(result, segmentation, hard_mask, soft_mask)``.

    Raises:
        ValueError:
            If a label or numeric parameter is invalid.
    """
    _validate_parameters(
        labels,
        blur_sigma_ratio,
        mask_grow_ratio,
        feather_ratio,
        blur_opacity,
    )

    image = ImageOps.exif_transpose(image).convert("RGB")
    rgb = np.asarray(image)
    height, width = rgb.shape[:2]
    shortest_side = min(height, width)

    # The parser returns one semantic class ID per image pixel.
    segmentation = get_parser().predict(image)

    selected_ids = [LABELS_TO_IDS[label] for label in labels]
    hard_mask = np.isin(segmentation, selected_ids).astype(np.uint8) * 255

    # Close small holes that can appear inside detected body regions.
    close_size = _odd_kernel_size(shortest_side * 0.003)
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (close_size, close_size),
    )
    hard_mask = cv2.morphologyEx(
        hard_mask,
        cv2.MORPH_CLOSE,
        close_kernel,
    )

    # Expand the mask slightly so narrow edges are not left visible.
    if mask_grow_ratio > 0:
        grow_size = _odd_kernel_size(shortest_side * mask_grow_ratio)
        grow_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (grow_size, grow_size),
        )
        hard_mask = cv2.dilate(hard_mask, grow_kernel, iterations=1)

    # Scale blur strength with image size for resolution-independent results.
    blur_sigma = max(1.0, shortest_side * blur_sigma_ratio)
    blurred_rgb = cv2.GaussianBlur(
        rgb,
        (0, 0),
        sigmaX=blur_sigma,
        sigmaY=blur_sigma,
    )

    # Feathering creates a smooth transition into the original image.
    if feather_ratio > 0:
        feather_size = _odd_kernel_size(shortest_side * feather_ratio)
        soft_mask = cv2.GaussianBlur(
            hard_mask,
            (feather_size, feather_size),
            sigmaX=0,
        )
    else:
        soft_mask = hard_mask

    alpha = (soft_mask.astype(np.float32) / 255.0)[..., None]
    alpha = np.clip(alpha * blur_opacity, 0.0, 1.0)

    output = (
        rgb.astype(np.float32) * (1.0 - alpha)
        + blurred_rgb.astype(np.float32) * alpha
    )
    output = np.clip(output, 0, 255).astype(np.uint8)
    result = Image.fromarray(output)

    if return_debug:
        return result, segmentation, hard_mask, soft_mask

    return result


def process_image(
    input_path: str | Path,
    output_path: str | Path,
    *,
    labels: Sequence[str] = DEFAULT_LABELS,
    blur_sigma_ratio: float = 0.050,
    mask_grow_ratio: float = 0.003,
    feather_ratio: float = 0.006,
    blur_opacity: float = 1.0,
    mask_output_path: str | Path | None = None,
) -> Path:
    """
    Process one image file and save the blurred result.

    Args:
        input_path:
            Path to the source image.
        output_path:
            Path for the processed image.
        labels:
            Semantic regions to blur.
        blur_sigma_ratio:
            Blur strength relative to the shortest image dimension.
        mask_grow_ratio:
            Amount used to expand the detected mask.
        feather_ratio:
            Amount used to soften mask edges.
        blur_opacity:
            Blur blend strength from 0.0 to 1.0.
        mask_output_path:
            Optional path for saving the generated hard mask.

    Returns:
        The saved output path.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    with Image.open(input_path) as source:
        result, _, hard_mask, _ = blur_body_regions(
            source,
            labels=labels,
            blur_sigma_ratio=blur_sigma_ratio,
            mask_grow_ratio=mask_grow_ratio,
            feather_ratio=feather_ratio,
            blur_opacity=blur_opacity,
            return_debug=True,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    save_options = {}
    if output_path.suffix.lower() in {".jpg", ".jpeg"}:
        save_options = {"quality": 95, "subsampling": 0, "optimize": True}

    result.save(output_path, **save_options)

    if mask_output_path is not None:
        mask_output_path = Path(mask_output_path)
        mask_output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(hard_mask).save(mask_output_path)

    return output_path


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Blur selected body regions in a product or fashion image."
    )
    parser.add_argument("input", help="Path to the source image.")
    parser.add_argument("output", help="Path for the processed image.")
    parser.add_argument(
        "--labels",
        nargs="+",
        default=list(DEFAULT_LABELS),
        help="Semantic labels to blur.",
    )
    parser.add_argument(
        "--blur",
        type=float,
        default=0.050,
        dest="blur_sigma_ratio",
        help="Blur strength ratio. Default: 0.050",
    )
    parser.add_argument(
        "--grow",
        type=float,
        default=0.003,
        dest="mask_grow_ratio",
        help="Mask expansion ratio. Default: 0.003",
    )
    parser.add_argument(
        "--feather",
        type=float,
        default=0.006,
        dest="feather_ratio",
        help="Mask feather ratio. Default: 0.006",
    )
    parser.add_argument(
        "--opacity",
        type=float,
        default=1.0,
        dest="blur_opacity",
        help="Blur blend opacity from 0.0 to 1.0. Default: 1.0",
    )
    parser.add_argument(
        "--mask-output",
        default=None,
        help="Optional path for saving the generated mask.",
    )
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    saved_path = process_image(
        args.input,
        args.output,
        labels=args.labels,
        blur_sigma_ratio=args.blur_sigma_ratio,
        mask_grow_ratio=args.mask_grow_ratio,
        feather_ratio=args.feather_ratio,
        blur_opacity=args.blur_opacity,
        mask_output_path=args.mask_output,
    )
    print(f"Saved processed image to: {saved_path}")


if __name__ == "__main__":
    main()
