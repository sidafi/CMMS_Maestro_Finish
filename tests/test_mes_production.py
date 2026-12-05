import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from mes import MachineStatus, ProductionTracker
from mes.report import format_work_order_report


class ProductionTrackerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tracker = ProductionTracker(
            Path(self.temp_dir.name) / "mes.sqlite3"
        )
        self.started_at = datetime(2026, 10, 12, 10, 0, tzinfo=timezone.utc)
        self.tracker.start_work_order(
            "WO-001",
            "SKU-001",
            10,
            started_at=self.started_at,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_metrics_follow_production_formulas(self):
        self.tracker.record_object_event(
            "SKU-001",
            event_id="object-1",
            detected_at=self.started_at + timedelta(minutes=2),
        )
        self.tracker.record_object_event(
            "SKU-001",
            event_id="object-2",
            detected_at=self.started_at + timedelta(minutes=5),
        )
        observed_at = self.started_at + timedelta(minutes=5)

        metrics = self.tracker.get_work_order_metrics(observed_at=observed_at)

        self.assertEqual(metrics.gross_output, 2)
        self.assertEqual(metrics.remaining, 8)
        self.assertEqual(metrics.progress_percent, 20.0)
        self.assertEqual(metrics.observation_minutes, 5.0)
        self.assertEqual(metrics.production_rate_per_minute, 0.4)
        self.assertEqual(metrics.eta_minutes, 20.0)
        self.assertEqual(metrics.status, "ACTIVE")
        self.assertEqual(metrics.machine_status, MachineStatus.UNKNOWN)
        self.assertIsNone(metrics.machine_status_changed_at)

    def test_remaining_never_becomes_negative(self):
        for index in range(12):
            self.tracker.record_object_event(
                "SKU-001",
                event_id="over-target-{}".format(index),
                detected_at=self.started_at + timedelta(seconds=index + 1),
            )

        metrics = self.tracker.get_work_order_metrics(
            observed_at=self.started_at + timedelta(minutes=1)
        )

        self.assertEqual(metrics.gross_output, 12)
        self.assertEqual(metrics.remaining, 0)
        self.assertEqual(metrics.progress_percent, 120.0)

    def test_duplicate_event_id_is_rejected_and_not_counted_twice(self):
        self.tracker.record_object_event(
            "SKU-001",
            event_id="same-object",
            detected_at=self.started_at + timedelta(seconds=1),
        )

        with self.assertRaises(ValueError):
            self.tracker.record_object_event(
                "SKU-001",
                event_id="same-object",
                detected_at=self.started_at + timedelta(seconds=2),
            )

        metrics = self.tracker.get_work_order_metrics(
            observed_at=self.started_at + timedelta(minutes=1)
        )
        self.assertEqual(metrics.gross_output, 1)

    def test_wrong_sku_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.tracker.record_object_event(
                "SKU-OTHER",
                detected_at=self.started_at + timedelta(seconds=1),
            )

        self.assertEqual(
            self.tracker.get_work_order_metrics(
                observed_at=self.started_at + timedelta(minutes=1)
            ).gross_output,
            0,
        )

    def test_only_one_active_work_order_is_allowed(self):
        with self.assertRaisesRegex(ValueError, "still active"):
            self.tracker.start_work_order("WO-002", "SKU-002", 5)

    def test_machine_status_history_records_changes_only(self):
        first_change = self.tracker.set_machine_status(
            MachineStatus.RUNNING,
            changed_at=self.started_at + timedelta(seconds=2),
        )
        repeated_status = self.tracker.set_machine_status(
            MachineStatus.RUNNING,
            changed_at=self.started_at + timedelta(seconds=3),
        )
        self.tracker.set_machine_status(
            MachineStatus.STOPPED,
            changed_at=self.started_at + timedelta(minutes=1),
        )

        self.assertEqual(first_change.changed_at, repeated_status.changed_at)
        self.assertEqual(
            [change.status for change in self.tracker.get_machine_status_history()],
            [MachineStatus.RUNNING, MachineStatus.STOPPED],
        )
        metrics = self.tracker.get_work_order_metrics(
            observed_at=self.started_at + timedelta(minutes=2)
        )
        self.assertEqual(metrics.machine_status, MachineStatus.STOPPED)
        self.assertEqual(
            metrics.machine_status_changed_at,
            self.started_at + timedelta(minutes=1),
        )

    def test_completed_order_rejects_additional_object_events(self):
        self.tracker.complete_work_order(
            "WO-001",
            completed_at=self.started_at + timedelta(minutes=1),
        )

        with self.assertRaisesRegex(ValueError, "without an active work order"):
            self.tracker.record_object_event(
                "SKU-001",
                detected_at=self.started_at + timedelta(minutes=2),
            )

    def test_zero_observation_time_has_no_rate_or_eta(self):
        self.tracker.record_object_event(
            "SKU-001",
            event_id="instant-object",
            detected_at=self.started_at,
        )

        metrics = self.tracker.get_work_order_metrics(
            observed_at=self.started_at
        )

        self.assertEqual(metrics.production_rate_per_minute, 0.0)
        self.assertIsNone(metrics.eta_minutes)

    def test_event_and_status_timestamps_must_be_timezone_aware(self):
        with self.assertRaisesRegex(ValueError, "include a timezone"):
            self.tracker.record_object_event(
                "SKU-001",
                detected_at=datetime(2026, 10, 12, 10, 1),
            )

    def test_object_events_remain_available_after_tracker_reopens(self):
        self.tracker.record_object_event(
            "SKU-001",
            event_id="persistent-object",
            detected_at=self.started_at + timedelta(seconds=1),
            confidence=0.95,
            length_estimate_mm=135.2,
            width_estimate_mm=103.4,
            measurement_method="bbox_homography_estimate",
        )
        reopened = ProductionTracker(self.tracker.database_path)

        events = reopened.get_object_events("WO-001")

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_id, "persistent-object")
        self.assertEqual(events[0].confidence, 0.95)
        self.assertEqual(events[0].length_estimate_mm, 135.2)
        self.assertEqual(events[0].width_estimate_mm, 103.4)
        self.assertEqual(
            events[0].measurement_method,
            "bbox_homography_estimate",
        )

    def test_dimension_estimates_require_both_positive_values_and_method(self):
        with self.assertRaisesRegex(ValueError, "both be finite positive"):
            self.tracker.record_object_event(
                "SKU-001",
                event_id="partial-dimension",
                length_estimate_mm=135.0,
            )

        with self.assertRaisesRegex(ValueError, "measurement_method is required"):
            self.tracker.record_object_event(
                "SKU-001",
                event_id="missing-dimension-method",
                length_estimate_mm=135.0,
                width_estimate_mm=103.0,
            )

    def test_read_only_report_shows_over_target_and_estimates(self):
        self.tracker.record_object_event(
            "SKU-001",
            event_id="report-event",
            detected_at=self.started_at + timedelta(seconds=1),
            confidence=0.95,
            length_estimate_mm=135.2,
            width_estimate_mm=103.4,
            measurement_method="bbox_homography_estimate",
        )
        metrics = self.tracker.get_work_order_metrics(
            observed_at=self.started_at + timedelta(minutes=1)
        )
        report = format_work_order_report(
            metrics,
            event_count=1,
            include_events=True,
            events=self.tracker.get_object_events("WO-001"),
        )

        self.assertIn("Gross output: 1", report)
        self.assertIn("Object events in database: 1", report)
        self.assertIn(
            "estimated dimensions=135.2x103.4 mm "
            "(bbox_homography_estimate)",
            report,
        )

    def test_mandor_command_status_history_records_real_changes(self):
        first = self.tracker.set_mandor_command_status(
            "NORMAL",
            255,
            changed_at=self.started_at + timedelta(seconds=1),
        )
        repeated = self.tracker.set_mandor_command_status(
            "NORMAL",
            255,
            changed_at=self.started_at + timedelta(seconds=2),
        )
        self.tracker.set_mandor_command_status(
            "WARNING",
            220,
            changed_at=self.started_at + timedelta(seconds=3),
        )

        self.assertEqual(first.changed_at, repeated.changed_at)
        self.assertTrue(first.changed)
        self.assertFalse(repeated.changed)
        self.assertEqual(
            [
                (change.status, change.pwm)
                for change in self.tracker.get_mandor_command_status_history()
            ],
            [("NORMAL", 255), ("WARNING", 220)],
        )

    def test_mandor_status_rejects_invalid_pwm_and_unaware_time(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.tracker.set_mandor_command_status("KRITIS", 220)

        with self.assertRaisesRegex(ValueError, "include a timezone"):
            self.tracker.set_mandor_command_status(
                "NORMAL",
                255,
                changed_at=datetime(2026, 10, 12, 10, 1),
            )


if __name__ == "__main__":
    unittest.main()
