"""Publish read-only sensor and MES snapshots for the MAESTRO display."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import threading
import time
from typing import Mapping, Optional

import paho.mqtt.client as mqtt

from .mqtt_status import (
    DEFAULT_BROKER,
    DEFAULT_PORT,
    DEFAULT_TOPIC as DEFAULT_COMMAND_TOPIC,
    parse_command_payload,
)
from .production import ProductionTracker


DEFAULT_SENSOR_TOPIC = "mesin/monitoring/data"
DEFAULT_DISPLAY_TOPIC = "polman/maestro/data"
DEFAULT_CLIENT_ID = "MAESTRO_DISPLAY_BRIDGE"
SENSOR_FIELDS = {
    "arus": "arus",
    "suhu_objek": "suhu",
    "kecepatan": "rpm",
    "getaran": "getaran",
}


def parse_sensor_payload(payload: bytes) -> dict:
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("sensor message is not valid UTF-8 JSON") from error
    if not isinstance(data, dict):
        raise ValueError("sensor payload must be a JSON object")

    sensor_data = {}
    for source_field, display_field in SENSOR_FIELDS.items():
        value = data.get(source_field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                "sensor field {!r} must be a number".format(source_field)
            )
        if not math.isfinite(value):
            raise ValueError(
                "sensor field {!r} must be finite".format(source_field)
            )
        sensor_data[display_field] = float(value)
    return sensor_data


def _isoformat(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def build_display_payload(
    tracker: ProductionTracker,
    sensor_data: Optional[Mapping[str, float]],
    sensor_age_s: Optional[float],
    sensor_timeout_s: float,
    observed_at: Optional[datetime] = None,
) -> dict:
    timestamp = observed_at or datetime.now(timezone.utc)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("observed_at must include a timezone")

    sensor_is_fresh = (
        sensor_data is not None
        and sensor_age_s is not None
        and sensor_age_s <= sensor_timeout_s
    )
    payload = {
        "schema_version": 1,
        "published_at": _isoformat(timestamp),
        "sensor_stale": not sensor_is_fresh,
        "sensor_age_s": (
            round(sensor_age_s, 2) if sensor_age_s is not None else None
        ),
        "suhu": sensor_data["suhu"] if sensor_is_fresh else None,
        "arus": sensor_data["arus"] if sensor_is_fresh else None,
        "getaran": sensor_data["getaran"] if sensor_is_fresh else None,
        "rpm": sensor_data["rpm"] if sensor_is_fresh else None,
        "wo": None,
        "sku": None,
        "batch": None,
        "line": None,
        "operator": None,
        "target_qty": None,
        "total_output": None,
        "remaining_qty": None,
        "actual_speed": None,
        "std_speed": None,
        "start_etc": None,
        "run_time": None,
        "downtime": None,
        "good_qty": None,
        "defect_qty": None,
        "production_status": None,
        "availability_pct": None,
        "performance_pct": None,
        "quality_pct": None,
        "oee_pct": None,
        "controller_status": None,
        "commanded_pwm": None,
        "command_changed_at": None,
        "actual_machine_state": None,
    }

    try:
        metrics = tracker.get_work_order_metrics(observed_at=timestamp)
    except LookupError:
        metrics = None

    if metrics is not None:
        payload.update(
            {
                "wo": metrics.work_order_id,
                "sku": metrics.product_id,
                "target_qty": metrics.target_quantity,
                "total_output": metrics.gross_output,
                "remaining_qty": metrics.remaining,
                "actual_speed": round(
                    metrics.production_rate_per_minute, 2
                ),
                "start_etc": "{} | ETA {}".format(
                    metrics.started_at.astimezone(timezone.utc).strftime(
                        "%Y-%m-%d %H:%M UTC"
                    ),
                    (
                        "{:.1f} min".format(metrics.eta_minutes)
                        if metrics.eta_minutes is not None
                        else "N/A"
                    ),
                ),
            }
        )

    command_history = tracker.get_mandor_command_status_history()
    if command_history:
        latest_command = command_history[-1]
        payload["controller_status"] = latest_command.status
        payload["commanded_pwm"] = latest_command.pwm
        payload["command_changed_at"] = _isoformat(
            latest_command.changed_at
        )

    return payload


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Forward read-only MAESTRO sensor and MES snapshots to the "
            "ESP32 display. This process never publishes motor commands."
        )
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/maestro_mes.sqlite3"),
    )
    parser.add_argument("--broker", default=DEFAULT_BROKER)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--sensor-topic", default=DEFAULT_SENSOR_TOPIC)
    parser.add_argument("--command-topic", default=DEFAULT_COMMAND_TOPIC)
    parser.add_argument("--display-topic", default=DEFAULT_DISPLAY_TOPIC)
    parser.add_argument("--client-id", default=DEFAULT_CLIENT_ID)
    parser.add_argument("--publish-interval", type=float, default=1.0)
    parser.add_argument("--sensor-timeout", type=float, default=3.0)
    return parser.parse_args()


def main():
    args = parse_args()
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    if (
        not args.broker.strip()
        or not args.sensor_topic.strip()
        or not args.command_topic.strip()
        or not args.display_topic.strip()
        or not args.client_id.strip()
    ):
        raise ValueError("broker, topics, and client ID must be non-empty")
    if args.publish_interval <= 0 or args.sensor_timeout <= 0:
        raise ValueError("publish interval and sensor timeout must be positive")
    if args.display_topic in (args.sensor_topic, args.command_topic):
        raise ValueError("display topic must differ from input topics")

    tracker = ProductionTracker(args.database)
    state_lock = threading.Lock()
    latest_sensor = {"data": None, "received_at": None}

    def on_connect(client, userdata, flags, reason_code, properties=None):
        del userdata, flags, properties
        if reason_code != 0:
            print(
                "MQTT connection failed with reason code {}".format(
                    reason_code
                )
            )
            client.disconnect()
            return
        for topic in (args.sensor_topic, args.command_topic):
            result, _ = client.subscribe(topic, qos=0)
            if result != mqtt.MQTT_ERR_SUCCESS:
                print(
                    "Could not subscribe to {} (MQTT result {})".format(
                        topic,
                        result,
                    )
                )
                client.disconnect()
                return
        print(
            "Connected read-only to {}:{}; listening on {} and {}; "
            "display snapshots publish on {}".format(
                args.broker,
                args.port,
                args.sensor_topic,
                args.command_topic,
                args.display_topic,
            )
        )

    def on_message(client, userdata, message):
        del client, userdata
        if message.topic == args.sensor_topic:
            try:
                sensor_data = parse_sensor_payload(message.payload)
            except ValueError as error:
                print(
                    "Ignored invalid sensor message on {}: {}".format(
                        message.topic,
                        error,
                    )
                )
                return
            with state_lock:
                latest_sensor["data"] = sensor_data
                latest_sensor["received_at"] = time.monotonic()
            return

        if message.topic == args.command_topic:
            try:
                status, pwm = parse_command_payload(message.payload)
                change = tracker.set_mandor_command_status(status, pwm)
            except (ValueError, UnicodeDecodeError) as error:
                print(
                    "Ignored invalid command message on {}: {}".format(
                        message.topic,
                        error,
                    )
                )
                return
            if change.changed:
                print(
                    "Recorded controller command {} PWM={} at {}".format(
                        change.status,
                        change.pwm,
                        change.changed_at.isoformat(),
                    )
                )

    def on_disconnect(
        client,
        userdata,
        disconnect_flags,
        reason_code,
        properties=None,
    ):
        del client, userdata, disconnect_flags, properties
        print("MQTT disconnected (reason code {})".format(reason_code))

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=args.client_id,
    )
    client.on_connect = on_connect
    client.on_message = on_message
    client.on_disconnect = on_disconnect
    client.connect(args.broker, args.port, keepalive=60)
    client.loop_start()

    try:
        while True:
            with state_lock:
                sensor_data = latest_sensor["data"]
                received_at = latest_sensor["received_at"]
            sensor_age = (
                time.monotonic() - received_at
                if received_at is not None
                else None
            )
            snapshot = build_display_payload(
                tracker,
                sensor_data,
                sensor_age,
                args.sensor_timeout,
            )
            result = client.publish(
                args.display_topic,
                json.dumps(snapshot, allow_nan=False),
                qos=0,
                retain=False,
            )
            if result.rc != mqtt.MQTT_ERR_SUCCESS:
                print(
                    "Could not publish display snapshot (MQTT result {})"
                    .format(result.rc)
                )
            time.sleep(args.publish_interval)
    except KeyboardInterrupt:
        print("Stopping read-only display bridge.")
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
