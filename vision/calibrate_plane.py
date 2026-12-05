"""Create an image-to-millimeter plane calibration from a known-size object."""

import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Click the four corners of a flat, known-size rectangular object "
            "in an image from the fixed overhead camera."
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
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_archive_image(archive_path, image_name):
    with ZipFile(str(archive_path), "r") as archive:
        matches = [
            name
            for name in archive.namelist()
            if Path(name).name == image_name
        ]
        if len(matches) != 1:
            raise ValueError(
                "Expected exactly one archive entry named {!r}; found {}.".format(
                    image_name,
                    len(matches),
                )
            )
        encoded = np.frombuffer(archive.read(matches[0]), dtype=np.uint8)

    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image {!r}.".format(image_name))
    return image, matches[0]


def click_corners(image):
    image_height, image_width = image.shape[:2]
    preview_scale = min(1.0, 1280.0 / image_width, 900.0 / image_height)
    preview_width = int(round(image_width * preview_scale))
    preview_height = int(round(image_height * preview_scale))
    preview = cv2.resize(
        image,
        (preview_width, preview_height),
        interpolation=cv2.INTER_AREA,
    )
    scale_x = image_width / float(preview_width)
    scale_y = image_height / float(preview_height)
    points = []
    window_name = "Reference object corners"

    def on_mouse(event, x, y, flags, _parameter):
        del flags
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append(
                (
                    float(x) * scale_x,
                    float(y) * scale_y,
                )
            )

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)
    try:
        while True:
            display = preview.copy()
            cv2.putText(
                display,
                "Click 4 corners clockwise; first edge must be LENGTH. "
                "Enter=save, Backspace=undo, R=reset, Esc=cancel",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                "Click 4 corners clockwise; first edge must be LENGTH. "
                "Enter=save, Backspace=undo, R=reset, Esc=cancel",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            preview_points = [
                (int(round(x / scale_x)), int(round(y / scale_y)))
                for x, y in points
            ]
            for index, point in enumerate(preview_points):
                cv2.circle(display, point, 7, (0, 0, 255), -1)
                cv2.putText(
                    display,
                    str(index + 1),
                    (point[0] + 8, point[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            if len(preview_points) > 1:
                cv2.polylines(
                    display,
                    [np.asarray(preview_points, dtype=np.int32)],
                    len(preview_points) == 4,
                    (255, 0, 0),
                    2,
                )

            cv2.imshow(window_name, display)
            key = cv2.waitKey(30) & 0xFF
            if key in (10, 13) and len(points) == 4:
                return np.asarray(points, dtype=np.float32)
            if key == 27:
                raise KeyboardInterrupt("Calibration cancelled.")
            if key in (8, 127) and points:
                points.pop()
            if key in (ord("r"), ord("R")):
                points.clear()
    finally:
        cv2.destroyWindow(window_name)


def create_calibration(
    image_points,
    length_mm,
    width_mm,
    image_size_px,
    archive_entry,
    reference_sku,
):
    if not math.isfinite(length_mm) or length_mm <= 0:
        raise ValueError("length_mm must be a finite positive number")
    if not math.isfinite(width_mm) or width_mm <= 0:
        raise ValueError("width_mm must be a finite positive number")
    points = np.asarray(image_points, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("image_points must contain four finite (x, y) points")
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

    plane_points = np.asarray(
        [
            [0.0, 0.0],
            [length_mm, 0.0],
            [length_mm, width_mm],
            [0.0, width_mm],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(points, plane_points)
    if not np.isfinite(transform).all() or abs(np.linalg.det(transform)) < 1e-12:
        raise ValueError("Selected corners do not define a usable plane transform")

    return {
        "schema_version": 1,
        "coordinate_space": "image_pixels_to_belt_plane_millimeters",
        "image_size_px": [int(image_size_px[0]), int(image_size_px[1])],
        "reference": {
            "archive_entry": archive_entry,
            "product_id": reference_sku,
            "length_mm": length_mm,
            "width_mm": width_mm,
            "corners_px_clockwise_long_edge_first": points.tolist(),
        },
        "image_to_plane_mm": transform.tolist(),
        "limitations": [
            "This transform assumes a fixed camera and a flat belt plane.",
            "It does not measure object height or correct lens distortion.",
            (
                "The reference dimensions are used to define the scale; "
                "the reference object cannot independently validate that scale."
            ),
            (
                "Validate with other independently measured objects and the "
                "same camera resolution before using for quality decisions."
            ),
        ],
    }


def main():
    args = parse_args()
    if not args.archive.is_file():
        raise FileNotFoundError("ZIP archive not found: {}".format(args.archive))

    image, archive_entry = load_archive_image(args.archive, args.image)
    image_height, image_width = image.shape[:2]
    print("Image: {} ({} x {})".format(args.image, image_width, image_height))
    print("Reference SKU: {}".format(args.reference_sku))
    print(
        "Click the object's four outer corners in order around its perimeter. "
        "The first edge must be the stated length ({} mm).".format(
            args.length_mm
        )
    )
    image_points = click_corners(image)
    calibration = create_calibration(
        image_points=image_points,
        length_mm=args.length_mm,
        width_mm=args.width_mm,
        image_size_px=(image_width, image_height),
        archive_entry=archive_entry,
        reference_sku=args.reference_sku,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(calibration, indent=2),
        encoding="utf-8",
    )
    print("Calibration saved to: {}".format(args.output.resolve()))
    print(
        "This is a prototype calibration, not yet a verified "
        "measurement system."
    )


if __name__ == "__main__":
    main()
