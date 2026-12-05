"""Validate a saved belt-plane calibration against known-size objects."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from calibrate_plane import click_corners, load_archive_image


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Measure a known-size object using an existing calibration. "
            "This validates the transform and does not create a new one."
        )
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument(
        "--image",
        required=True,
        help="Exact image filename stored in the ZIP archive.",
    )
    parser.add_argument("--reference-sku", required=True)
    parser.add_argument("--length-mm", type=float, required=True)
    parser.add_argument("--width-mm", type=float, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    return parser.parse_args()


def measure_reference(
    image_points,
    image_to_plane,
    image_size_px,
    length_mm,
    width_mm,
):
    points = np.asarray(image_points, dtype=np.float32)
    transform = np.asarray(image_to_plane, dtype=np.float64)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("image_points must contain four finite (x, y) points")
    if transform.shape != (3, 3) or not np.isfinite(transform).all():
        raise ValueError("image_to_plane must be a finite 3x3 matrix")
    if (
        not math.isfinite(length_mm)
        or not math.isfinite(width_mm)
        or length_mm <= 0
        or width_mm <= 0
    ):
        raise ValueError("reference dimensions must be finite and positive")
    image_width, image_height = image_size_px
    if (
        np.any(points[:, 0] < 0)
        or np.any(points[:, 0] >= image_width)
        or np.any(points[:, 1] < 0)
        or np.any(points[:, 1] >= image_height)
    ):
        raise ValueError("selected corners must lie inside the source image")
    if not cv2.isContourConvex(np.round(points).astype(np.int32)):
        raise ValueError(
            "selected corners must form a convex quadrilateral in perimeter order"
        )

    projected = cv2.perspectiveTransform(
        points.reshape(1, 4, 2),
        transform,
    )[0]
    edge_lengths = np.linalg.norm(
        np.roll(projected, -1, axis=0) - projected,
        axis=1,
    )
    measured_dimensions = sorted(
        [
            float((edge_lengths[0] + edge_lengths[2]) / 2.0),
            float((edge_lengths[1] + edge_lengths[3]) / 2.0),
        ],
        reverse=True,
    )
    expected_dimensions = sorted(
        [float(length_mm), float(width_mm)],
        reverse=True,
    )
    errors = [
        measured - expected
        for measured, expected in zip(
            measured_dimensions,
            expected_dimensions,
        )
    ]
    error_percent = [
        error / expected * 100.0
        for error, expected in zip(errors, expected_dimensions)
    ]
    return {
        "measured_length_mm": measured_dimensions[0],
        "measured_width_mm": measured_dimensions[1],
        "expected_length_mm": expected_dimensions[0],
        "expected_width_mm": expected_dimensions[1],
        "length_error_mm": errors[0],
        "width_error_mm": errors[1],
        "length_error_percent": error_percent[0],
        "width_error_percent": error_percent[1],
        "projected_corners_mm": projected.tolist(),
    }


def main():
    args = parse_args()
    if not args.archive.is_file():
        raise FileNotFoundError("ZIP archive not found: {}".format(args.archive))
    if not args.calibration.is_file():
        raise FileNotFoundError(
            "Calibration JSON not found: {}".format(args.calibration)
        )

    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    image, archive_entry = load_archive_image(args.archive, args.image)
    image_height, image_width = image.shape[:2]
    expected_image_size = calibration.get("image_size_px")
    if expected_image_size != [image_width, image_height]:
        raise ValueError(
            "Image size {}x{} does not match calibration image_size_px {}. "
            "Use images from the same camera view, resolution, and crop.".format(
                image_width,
                image_height,
                expected_image_size,
            )
        )

    print(
        "Validation image: {} ({} x {})".format(
            archive_entry,
            image_width,
            image_height,
        )
    )
    print(
        "Validation SKU: {} (known dimensions: {} x {} mm)".format(
            args.reference_sku,
            args.length_mm,
            args.width_mm,
        )
    )
    print(
        "Click the four outer corners clockwise around the object. "
        "This reads the existing calibration and will not overwrite it."
    )
    points = click_corners(image)
    result = measure_reference(
        image_points=points,
        image_to_plane=calibration["image_to_plane_mm"],
        image_size_px=(image_width, image_height),
        length_mm=args.length_mm,
        width_mm=args.width_mm,
    )
    print("Measured length: {:.2f} mm".format(result["measured_length_mm"]))
    print("Measured width:  {:.2f} mm".format(result["measured_width_mm"]))
    print(
        "Length error:    {:+.2f} mm ({:+.2f}%)".format(
            result["length_error_mm"],
            result["length_error_percent"],
        )
    )
    print(
        "Width error:     {:+.2f} mm ({:+.2f}%)".format(
            result["width_error_mm"],
            result["width_error_percent"],
        )
    )
    print(
        "Compare with dimensions measured using a physical measuring tool. "
        "Workbook nominal dimensions are only provisional references."
    )


if __name__ == "__main__":
    main()
