"""Read-only command-line report for a MES work order."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .production import (
    MandorCommandStatus,
    ObjectEvent,
    ProductionTracker,
    WorkOrderMetrics,
)


def format_work_order_report(
    metrics: WorkOrderMetrics,
    event_count: int,
    include_events: bool = False,
    events: Optional[Sequence[ObjectEvent]] = None,
    mandor_status: Optional[MandorCommandStatus] = None,
) -> str:
    lines = [
        "Work order: {}".format(metrics.work_order_id),
        "SKU: {}".format(metrics.product_id),
        "Status: {}".format(metrics.status),
        "Target: {}".format(metrics.target_quantity),
        "Gross output: {}".format(metrics.gross_output),
        "Remaining: {}".format(metrics.remaining),
        "Progress: {:.1f}%".format(metrics.progress_percent),
        "Machine status: {}".format(metrics.machine_status.value),
        "Object events in database: {}".format(event_count),
    ]
    if mandor_status is None:
        lines.append("Latest MAESTRO command status: not received")
    else:
        lines.append(
            "Latest MAESTRO command status: {} (PWM {}, {})".format(
                mandor_status.status,
                mandor_status.pwm,
                mandor_status.changed_at.isoformat(),
            )
        )
    if metrics.gross_output > metrics.target_quantity:
        lines.append(
            "Note: gross output exceeds target; extra output remains recorded."
        )

    if include_events:
        lines.append("Events:")
        if not events:
            lines.append("  (none)")
        else:
            for event in events:
                detected_at = event.detected_at.isoformat()
                details = [
                    "  {} {} confidence={}".format(
                        detected_at,
                        event.product_id,
                        (
                            "{:.3f}".format(event.confidence)
                            if event.confidence is not None
                            else "n/a"
                        ),
                    )
                ]
                if (
                    event.length_estimate_mm is not None
                    and event.width_estimate_mm is not None
                ):
                    details.append(
                        "estimated dimensions={:.1f}x{:.1f} mm ({})".format(
                            event.length_estimate_mm,
                            event.width_estimate_mm,
                            event.measurement_method or "method unspecified",
                        )
                    )
                lines.append("; ".join(details))
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Show saved MES metrics for one work order."
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/maestro_mes.sqlite3"),
    )
    parser.add_argument("--work-order-id", required=True)
    parser.add_argument(
        "--show-events",
        action="store_true",
        help="List event timestamps, confidences, and dimension estimates.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    tracker = ProductionTracker(args.database)
    metrics = tracker.get_work_order_metrics(args.work_order_id)
    events = tracker.get_object_events(args.work_order_id)
    mandor_status_history = tracker.get_mandor_command_status_history()
    print(
        format_work_order_report(
            metrics,
            event_count=len(events),
            include_events=args.show_events,
            events=events,
            mandor_status=(
                mandor_status_history[-1]
                if mandor_status_history
                else None
            ),
        )
    )


if __name__ == "__main__":
    main()
