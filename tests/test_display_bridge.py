import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from mes import ProductionTracker
from mes.display_bridge import build_display_payload, parse_sensor_payload


class DisplayBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tracker = ProductionTracker(
            Path(self.temp_dir.name) / "mes.sqlite3"
        )
        self.started_at = datetime.now(timezone.utc) - timedelta(minutes=5)
        self.tracker.start_work_order(
            "WO-DISPLAY-001",
            "SKU-001",
            10,
            started_at=self.started_at,
        )
        self.tracker.record_object_event(
            "SKU-001",
            event_id="display-event-1",
            detected_at=self.started_at + timedelta(minutes=1),
        )
        self.tracker.set_mandor_command_status("WARNING", 220)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_sensor_payload_maps_existing_firmware_field_names(self):
        sensor = parse_sensor_payload(
            b'{"arus":0.41,"suhu_objek":38.6,"kecepatan":120,'
            b'"getaran":9.7}'
        )

        self.assertEqual(sensor, {
            "arus": 0.41,
            "suhu": 38.6,
            "rpm": 120.0,
            "getaran": 9.7,
        })

    def test_sensor_payload_rejects_missing_invalid_and_non_finite_fields(self):
        for payload in (
            b'{"arus":0.41}',
            b'{"arus":true,"suhu_objek":38.6,"kecepatan":120,'
            b'"getaran":9.7}',
            b'{"arus":NaN,"suhu_objek":38.6,"kecepatan":120,'
            b'"getaran":9.7}',
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_sensor_payload(payload)

    def test_display_payload_contains_valid_data_and_marks_unknowns(self):
        observed_at = datetime.now(timezone.utc)
        payload = build_display_payload(
            self.tracker,
            {"arus": 0.41, "suhu": 38.6, "rpm": 120, "getaran": 9.7},
            sensor_age_s=0.2,
            sensor_timeout_s=3.0,
            observed_at=observed_at,
        )

        self.assertEqual(payload["schema_version"], 1)
        self.assertFalse(payload["sensor_stale"])
        self.assertEqual(payload["suhu"], 38.6)
        self.assertEqual(payload["wo"], "WO-DISPLAY-001")
        self.assertEqual(payload["sku"], "SKU-001")
        self.assertEqual(payload["target_qty"], 10)
        self.assertEqual(payload["total_output"], 1)
        self.assertEqual(payload["remaining_qty"], 9)
        self.assertEqual(payload["controller_status"], "WARNING")
        self.assertEqual(payload["commanded_pwm"], 220)
        for key in (
            "batch",
            "line",
            "operator",
            "std_speed",
            "run_time",
            "downtime",
            "good_qty",
            "defect_qty",
            "availability_pct",
            "performance_pct",
            "quality_pct",
            "oee_pct",
            "actual_machine_state",
        ):
            self.assertIsNone(payload[key], key)
        json.dumps(payload, allow_nan=False)

    def test_stale_sensor_values_are_null_not_zero(self):
        payload = build_display_payload(
            self.tracker,
            {"arus": 0.41, "suhu": 38.6, "rpm": 120, "getaran": 9.7},
            sensor_age_s=4.0,
            sensor_timeout_s=3.0,
        )

        self.assertTrue(payload["sensor_stale"])
        for key in ("arus", "suhu", "rpm", "getaran"):
            self.assertIsNone(payload[key], key)

    def test_missing_active_work_order_keeps_mes_values_unknown(self):
        self.tracker.complete_work_order("WO-DISPLAY-001")
        payload = build_display_payload(
            self.tracker,
            sensor_data=None,
            sensor_age_s=None,
            sensor_timeout_s=3.0,
        )

        self.assertIsNone(payload["wo"])
        self.assertIsNone(payload["target_qty"])
        self.assertIsNone(payload["total_output"])
        self.assertEqual(payload["controller_status"], "WARNING")


if __name__ == "__main__":
    unittest.main()
