"""Live five-SKU detection with crossing events written to the MES database."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import uuid

import cv2
import numpy as np

from mes import ProductionTracker


SKU_CLASS_IDS = {
    "SKU-001": 0,
    "SKU-002": 1,
    "SKU-003": 2,
    "SKU-004": 3,
    "SKU-005": 4,
}
MEASUREMENT_METHOD = "bbox_homography_estimate"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Detect the five MAESTRO SKUs, estimate dimensions for display, "
            "and record one MES event when a tracked object crosses a line."
        )
    )
    parser.add_argument("--weights", type=Path, default=Path("models/vision/best.pt"))
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("data/vision/belt_plane_calibration.json"),
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/maestro_mes.sqlite3"),
    )
    parser.add_argument("--work-order-id", required=True)
    parser.add_argument("--product-id", required=True, choices=sorted(SKU_CLASS_IDS))
    parser.add_argument("--target-quantity", required=True, type=int)
    parser.add_argument(
        "--source",
        default="1",
        help="OpenCV camera index or video path; defaults to webcam index 1.",
    )
    parser.add_argument("--line-axis", choices=("x", "y"), default="y")
    parser.add_argument("--line-position", type=float, default=0.5)
    parser.add_argument("--direction", choices=("positive", "negative"), default="positive")
    parser.add_argument("--confidence", type=float, default=0.40)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--camera-width", type=int, default=1920)
    parser.add_argument("--camera-height", type=int, default=1080)
    return parser.parse_args()


def estimate_bbox_dimensions(bbox, image_to_plane):
    """Project an axis-aligned detection box and return rough long/short mm."""
    x1, y1, x2, y2 = (float(value) for value in bbox)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("bbox coordinates must be finite")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox must have positive width and height")

    corners = np.asarray(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        dtype=np.float32,
    ).reshape(1, 4, 2)
    projected = cv2.perspectiveTransform(
        corners,
        np.asarray(image_to_plane, dtype=np.float64),
    )[0]
    edge_lengths = np.linalg.norm(
        np.roll(projected, -1, axis=0) - projected,
        axis=1,
    )
    dimensions = sorted(
        [
            float((edge_lengths[0] + edge_lengths[2]) / 2.0),
            float((edge_lengths[1] + edge_lengths[3]) / 2.0),
        ],
        reverse=True,
    )
    return dimensions[0], dimensions[1]


def crosses_counting_line(previous, current, line, direction):
    if direction == "positive":
        return previous < line <= current
    if direction == "negative":
        return previous > line >= current
    raise ValueError("direction must be 'positive' or 'negative'")


def update_class_history(
    class_history,
    track_id,
    class_id,
    window_size=5,
    required_votes=3,
):
    if window_size <= 0 or required_votes <= 0 or required_votes > window_size:
        raise ValueError("class vote settings must satisfy 0 < votes <= window")
    history = class_history.setdefault(track_id, [])
    history.append(class_id)
    del history[:-window_size]
    class_counts = Counter(history)
    stable_class_id, vote_count = class_counts.most_common(1)[0]
    if vote_count < required_votes:
        return None
    return stable_class_id


def _load_calibration(path):
    if not path.is_file():
        raise FileNotFoundError("Calibration JSON not found: {}".format(path))
    calibration = json.loads(path.read_text(encoding="utf-8"))
    image_size = calibration.get("image_size_px")
    transform = np.asarray(calibration.get("image_to_plane_mm"), dtype=np.float64)
    if (
        not isinstance(image_size, list)
        or len(image_size) != 2
        or any(not isinstance(value, int) or value <= 0 for value in image_size)
    ):
        raise ValueError("Calibration image_size_px must contain two positive integers")
    if transform.shape != (3, 3) or not np.isfinite(transform).all():
        raise ValueError("Calibration must contain a finite 3x3 image_to_plane_mm")
    return image_size, transform


def _validate_model_names(names):
    normalized = {
        int(class_id): str(name)
        for class_id, name in (
            names.items() if isinstance(names, dict) else enumerate(names)
        )
    }
    for product_id, class_id in SKU_CLASS_IDS.items():
        if normalized.get(class_id) != product_id:
            raise ValueError(
                "Checkpoint class mapping mismatch: class {} must be {}, found {!r}".format(
                    class_id,
                    product_id,
                    normalized.get(class_id),
                )
            )
    return normalized


def _ensure_work_order(tracker, work_order_id, product_id, target_quantity):
    try:
        metrics = tracker.get_work_order_metrics()
    except LookupError:
        tracker.start_work_order(work_order_id, product_id, target_quantity)
        return tracker.get_work_order_metrics()

    if (
        metrics.work_order_id != work_order_id
        or metrics.product_id != product_id
        or metrics.target_quantity != target_quantity
    ):
        raise ValueError(
            "An active work order already exists with different details: "
            "{} / {} / target {}.".format(
                metrics.work_order_id,
                metrics.product_id,
                metrics.target_quantity,
            )
        )
    return metrics


def _camera_source(value):
    try:
        return int(value)
    except ValueError:
        return value


def main():
    args = parse_args()
    if args.product_id not in SKU_CLASS_IDS:
        raise ValueError("Unsupported product_id")
    if args.target_quantity <= 0:
        raise ValueError("target-quantity must be a positive integer")
    if not 0.0 < args.confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if args.imgsz <= 0 or args.camera_width <= 0 or args.camera_height <= 0:
        raise ValueError("imgsz and camera dimensions must be positive")
    if not 0.0 < args.line_position < 1.0:
        raise ValueError("line-position must be greater than 0 and less than 1")
    if not args.weights.is_file():
        raise FileNotFoundError("Model weights not found: {}".format(args.weights))

    image_size, image_to_plane = _load_calibration(args.calibration)
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    class_names = _validate_model_names(model.names)
    print(
        "Verified model classes: {}".format(
            ", ".join(
                "{}={}".format(class_id, class_names[class_id])
                for class_id in range(5)
            )
        )
    )
    if len(class_names) > 5:
        print("Ignoring extra checkpoint classes: {}".format(
            ", ".join(class_names[index] for index in sorted(class_names) if index >= 5)
        ))

    source = _camera_source(args.source)
    capture = cv2.VideoCapture(source)
    if isinstance(source, int):
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            "Could not open camera/video source {!r}. Try --source 0 or --source 1.".format(
                args.source
            )
        )

    try:
        success, frame = capture.read()
        if not success or frame is None:
            raise RuntimeError("Camera opened but did not provide a readable frame")

        frame_height, frame_width = frame.shape[:2]
        dimensions_available = image_size == [frame_width, frame_height]
        if dimensions_available:
            print(
                "Calibration resolution matches live frames ({} x {}). "
                "Displayed and stored dimensions are estimates.".format(
                    frame_width,
                    frame_height,
                )
            )
        else:
            print(
                "WARNING: live frame is {} x {} but calibration is {} x {}. "
                "MES detections/events will work, but dimension estimates are "
                "disabled until camera resolution/crop matches.".format(
                    frame_width,
                    frame_height,
                    image_size[0],
                    image_size[1],
                )
            )

        tracker = ProductionTracker(args.database)
        metrics = _ensure_work_order(
            tracker,
            args.work_order_id,
            args.product_id,
            args.target_quantity,
        )
        event_count = metrics.gross_output
        run_id = uuid.uuid4().hex
        previous_centers = {}
        class_history = {}
        crossing_data = {}
        counted_tracks = set()
        line_coordinate = args.line_position
        axis_index = 0 if args.line_axis == "x" else 1
        print(
            "Work order {}: {} target {}; gross so far {}.".format(
                metrics.work_order_id,
                metrics.product_id,
                metrics.target_quantity,
                event_count,
            )
        )
        print(
            "Virtual line: {}={:.0%}; count direction {}. "
            "Press Q to stop.".format(
                args.line_axis,
                args.line_position,
                args.direction,
            )
        )

        while True:
            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=args.confidence,
                imgsz=args.imgsz,
                device=args.device,
                classes=list(range(5)),
                verbose=False,
            )[0]
            boxes = result.boxes
            ids = (
                boxes.id.int().cpu().tolist()
                if boxes.id is not None
                else None
            )
            coordinates = boxes.xyxy.cpu().numpy()
            class_ids = boxes.cls.int().cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            annotated = frame.copy()

            line_pixel = int(
                round(
                    args.line_position
                    * (frame_width if axis_index == 0 else frame_height)
                )
            )
            if axis_index == 0:
                cv2.line(
                    annotated,
                    (line_pixel, 0),
                    (line_pixel, frame_height - 1),
                    (255, 255, 0),
                    2,
                )
            else:
                cv2.line(
                    annotated,
                    (0, line_pixel),
                    (frame_width - 1, line_pixel),
                    (255, 255, 0),
                    2,
                )

            for index, bbox in enumerate(coordinates):
                class_id = class_ids[index]
                product_id = class_names[class_id]
                confidence = float(confidences[index])
                x1, y1, x2, y2 = (int(round(value)) for value in bbox)
                center = (
                    (x1 + x2) / 2.0 / frame_width,
                    (y1 + y2) / 2.0 / frame_height,
                )
                track_id = ids[index] if ids is not None else None
                stable_class_id = (
                    update_class_history(class_history, track_id, class_id)
                    if track_id is not None
                    else None
                )

                label = "{}{} {:.2f}".format(
                    product_id,
                    "" if stable_class_id is not None else "?",
                    confidence,
                )
                if track_id is not None:
                    label += " ID {}".format(track_id)
                if dimensions_available:
                    length_mm, width_mm = estimate_bbox_dimensions(
                        bbox,
                        image_to_plane,
                    )
                    label += " ~{:.0f}x{:.0f}mm".format(length_mm, width_mm)
                else:
                    length_mm = None
                    width_mm = None
                    label += " dims N/A"

                color = (
                    (0, 200, 0)
                    if stable_class_id is not None
                    and class_names[stable_class_id] == args.product_id
                    else (0, 165, 255)
                )
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(22, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )

                if track_id is None or track_id in counted_tracks:
                    continue
                current_position = center[axis_index]
                previous_position = previous_centers.get(track_id)
                previous_centers[track_id] = current_position
                if (
                    track_id not in crossing_data
                    and previous_position is not None
                    and crosses_counting_line(
                        previous_position,
                        current_position,
                        line_coordinate,
                        args.direction,
                    )
                ):
                    crossing_data[track_id] = (
                        bbox.copy(),
                        confidence,
                        datetime.now(timezone.utc),
                    )

                if track_id not in crossing_data or stable_class_id is None:
                    continue

                counted_tracks.add(track_id)
                crossing_bbox, crossing_confidence, crossed_at = crossing_data.pop(
                    track_id
                )
                stable_product_id = class_names[stable_class_id]
                if stable_product_id != args.product_id:
                    print(
                        "Not counted: track {} stabilized as {} after crossing; "
                        "active work order is {}.".format(
                            track_id,
                            stable_product_id,
                            args.product_id,
                        )
                    )
                    continue

                event_id = "{}-{}-{}".format(
                    run_id,
                    stable_class_id,
                    track_id,
                )
                if dimensions_available:
                    crossing_length_mm, crossing_width_mm = (
                        estimate_bbox_dimensions(crossing_bbox, image_to_plane)
                    )
                else:
                    crossing_length_mm = None
                    crossing_width_mm = None
                tracker.record_object_event(
                    product_id=stable_product_id,
                    event_id=event_id,
                    detected_at=crossed_at,
                    confidence=crossing_confidence,
                    length_estimate_mm=crossing_length_mm,
                    width_estimate_mm=crossing_width_mm,
                    measurement_method=(
                        MEASUREMENT_METHOD if dimensions_available else None
                    ),
                )
                event_count += 1
                print(
                    "MES event {}: {} confidence={:.3f} gross={}/{}".format(
                        event_id,
                        stable_product_id,
                        crossing_confidence,
                        event_count,
                        args.target_quantity,
                    )
                )

            cv2.putText(
                annotated,
                "WO {} | {} | MES gross {}/{} | dimensions: ESTIMATE only".format(
                    args.work_order_id,
                    args.product_id,
                    event_count,
                    args.target_quantity,
                ),
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("MAESTRO live CV + MES prototype", annotated)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
            success, frame = capture.read()
            if not success or frame is None:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    print(
        "Vision session ended. Physical machine status was not changed; "
        "status should be sourced from the Mandor/MQTT integration."
    )


if __name__ == "__main__":
    main()
