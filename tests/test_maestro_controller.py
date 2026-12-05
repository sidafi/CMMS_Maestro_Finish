import contextlib
import io
import json
from types import SimpleNamespace
import unittest

import mandor_live


class CriticalCommandTests(unittest.TestCase):
    def setUp(self):
        self.original_values = {
            name: getattr(mandor_live, name)
            for name in (
                "stable_status",
                "stable_pwm",
                "candidate_status",
                "candidate_count",
                "last_command_time",
                "mqtt_client",
            )
        }
        self.published = []
        self.publish_rc = mandor_live.mqtt.MQTT_ERR_SUCCESS

        class FakeMqttClient:
            def publish(inner_self, topic, payload, qos, retain):
                self.published.append(
                    {
                        "topic": topic,
                        "payload": payload,
                        "qos": qos,
                        "retain": retain,
                    }
                )
                return SimpleNamespace(rc=self.publish_rc)

        mandor_live.stable_status = None
        mandor_live.stable_pwm = 0
        mandor_live.candidate_status = "WARNING"
        mandor_live.candidate_count = 2
        mandor_live.last_command_time = 0
        mandor_live.mqtt_client = FakeMqttClient()

    def tearDown(self):
        for name, value in self.original_values.items():
            setattr(mandor_live, name, value)

    def test_critical_command_is_published_once_until_status_changes(self):
        with contextlib.redirect_stdout(io.StringIO()):
            mandor_live.proses_status("KRITIS")
            mandor_live.proses_status("KRITIS")

        self.assertEqual(len(self.published), 1)
        self.assertEqual(
            json.loads(self.published[0]["payload"]),
            {"status": "KRITIS", "pwm": 0},
        )
        self.assertEqual(mandor_live.stable_status, "KRITIS")
        self.assertIsNone(mandor_live.candidate_status)
        self.assertEqual(mandor_live.candidate_count, 0)

    def test_critical_command_retries_if_publish_fails(self):
        self.publish_rc = mandor_live.mqtt.MQTT_ERR_NO_CONN

        with contextlib.redirect_stdout(io.StringIO()):
            mandor_live.proses_status("KRITIS")
            mandor_live.proses_status("KRITIS")

        self.assertIsNone(mandor_live.stable_status)
