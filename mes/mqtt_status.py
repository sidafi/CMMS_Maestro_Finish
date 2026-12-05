"""Record MAESTRO's motor command status without controlling hardware."""

import argparse
import json
from pathlib import Path

import paho.mqtt.client as mqtt

from .production import ProductionTracker


DEFAULT_BROKER = "broker.emqx.io"
DEFAULT_PORT = 1883
DEFAULT_TOPIC = "mesin/kontrol/perintah"
DEFAULT_CLIENT_ID = "MAESTRO_MES_STATUS"


def parse_command_payload(payload):
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("message is not valid UTF-8 JSON") from error
    if not isinstance(data, dict):
        raise ValueError("command payload must be a JSON object")
    status = data.get("status")
    pwm = data.get("pwm")
    if not isinstance(status, str):
        raise ValueError("command payload must include a text status")
    if isinstance(pwm, bool) or not isinstance(pwm, int):
        raise ValueError("command payload must include an integer PWM")
    expected_pwm = {
        "NORMAL": 255,
        "WARNING": 220,
        "KRITIS": 0,
    }.get(status)
    if expected_pwm is None:
        raise ValueError("unrecognized MAESTRO status {!r}".format(status))
    if pwm != expected_pwm:
        raise ValueError(
            "PWM {} does not match Mandor status {} (expected {})".format(
                pwm,
                status,
                expected_pwm,
            )
        )
    return status, pwm


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Subscribe to MAESTRO motor commands and store status history in "
            "MES. This client is read-only and never publishes control commands."
        )
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/maestro_mes.sqlite3"),
    )
    parser.add_argument("--broker", default=DEFAULT_BROKER)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--client-id", default=DEFAULT_CLIENT_ID)
    return parser.parse_args()


def main():
    args = parse_args()
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    if not args.broker.strip() or not args.topic.strip() or not args.client_id.strip():
        raise ValueError("broker, topic, and client ID must be non-empty")

    tracker = ProductionTracker(args.database)

    def on_connect(client, userdata, flags, reason_code, properties=None):
        del userdata, flags, properties
        if reason_code != 0:
            print(
                "MQTT connection failed with reason code {}".format(reason_code)
            )
            client.disconnect()
            return
        result, _ = client.subscribe(args.topic, qos=0)
        if result != mqtt.MQTT_ERR_SUCCESS:
            print(
                "Could not subscribe to {} (MQTT result {})".format(
                    args.topic,
                    result,
                )
            )
            client.disconnect()
            return
        print(
            "Connected to {}:{}; subscribed read-only to {}".format(
                args.broker,
                args.port,
                args.topic,
            )
        )

    def on_message(client, userdata, message):
        del client, userdata
        if message.topic != args.topic:
            return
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
                "MAESTRO command status {} PWM={} changed at {}".format(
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
    print(
        "Connecting read-only MES status subscriber to {}:{}...".format(
            args.broker,
            args.port,
        )
    )
    client.connect(args.broker, args.port, keepalive=60)
    try:
        client.loop_forever()
    finally:
        client.disconnect()


if __name__ == "__main__":
    main()
