"""Persistent work-order, machine-status, and object-event tracking."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import math
from pathlib import Path
import sqlite3
from typing import Generator, Optional, Union
import uuid


DatabasePath = Union[str, Path]


class MachineStatus(str, Enum):
    UNKNOWN = "UNKNOWN"
    RUNNING = "RUNNING"
    IDLE = "IDLE"
    STOPPED = "STOPPED"
    FAULT = "FAULT"


@dataclass(frozen=True)
class MachineStatusChange:
    status: MachineStatus
    changed_at: datetime


@dataclass(frozen=True)
class MandorCommandStatus:
    status: str
    pwm: int
    changed_at: datetime
    changed: bool = True


@dataclass(frozen=True)
class ObjectEvent:
    event_id: str
    work_order_id: str
    product_id: str
    detected_at: datetime
    confidence: Optional[float]
    length_estimate_mm: Optional[float] = None
    width_estimate_mm: Optional[float] = None
    measurement_method: Optional[str] = None


@dataclass(frozen=True)
class WorkOrderMetrics:
    work_order_id: str
    product_id: str
    target_quantity: int
    gross_output: int
    remaining: int
    progress_percent: float
    observation_minutes: float
    production_rate_per_minute: float
    eta_minutes: Optional[float]
    status: str
    started_at: datetime
    closed_at: Optional[datetime]
    machine_status: MachineStatus
    machine_status_changed_at: Optional[datetime]


class ProductionTracker:
    """Store MES production records in a local SQLite database.

    Pass one event for each unique, accepted object that crosses the
    production counting point. Object detection and line-crossing logic
    belong to the vision module that will call ``record_object_event``.
    """

    def __init__(self, database_path: DatabasePath) -> None:
        self.database_path = Path(database_path).expanduser()
        self._initialize_schema()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.database_path), timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize_schema(self) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS work_orders (
                    work_order_id TEXT PRIMARY KEY,
                    product_id TEXT NOT NULL,
                    target_quantity INTEGER NOT NULL CHECK (target_quantity > 0),
                    status TEXT NOT NULL CHECK (
                        status IN ('ACTIVE', 'COMPLETED', 'CANCELLED')
                    ),
                    started_at TEXT NOT NULL,
                    closed_at TEXT
                )
                """
            )
            connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS one_active_work_order
                ON work_orders(status)
                WHERE status = 'ACTIVE'
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS object_events (
                    event_id TEXT PRIMARY KEY,
                    work_order_id TEXT NOT NULL
                        REFERENCES work_orders(work_order_id),
                    product_id TEXT NOT NULL,
                    detected_at TEXT NOT NULL,
                    confidence REAL CHECK (
                        confidence IS NULL OR
                        (confidence >= 0.0 AND confidence <= 1.0)
                    ),
                    length_estimate_mm REAL,
                    width_estimate_mm REAL,
                    measurement_method TEXT
                )
                """
            )
            event_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(object_events)"
                ).fetchall()
            }
            for column_name, column_type in (
                ("length_estimate_mm", "REAL"),
                ("width_estimate_mm", "REAL"),
                ("measurement_method", "TEXT"),
            ):
                if column_name not in event_columns:
                    connection.execute(
                        "ALTER TABLE object_events ADD COLUMN {} {}".format(
                            column_name,
                            column_type,
                        )
                    )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS object_events_by_work_order
                ON object_events(work_order_id, detected_at)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS machine_status_changes (
                    change_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    status TEXT NOT NULL CHECK (
                        status IN ('RUNNING', 'IDLE', 'STOPPED', 'FAULT')
                    ),
                    changed_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS mandor_command_status_changes (
                    change_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    status TEXT NOT NULL CHECK (
                        status IN ('NORMAL', 'WARNING', 'KRITIS')
                    ),
                    pwm INTEGER NOT NULL CHECK (pwm IN (0, 220, 255)),
                    changed_at TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def _required_text(value: str, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("{} must be a non-empty string".format(field_name))
        return value.strip()

    @staticmethod
    def _timestamp(value: Optional[datetime]) -> datetime:
        timestamp = value if value is not None else datetime.now(timezone.utc)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("timestamps must include a timezone")
        return timestamp.astimezone(timezone.utc)

    @staticmethod
    def _encode_timestamp(value: datetime) -> str:
        return value.isoformat(timespec="microseconds").replace("+00:00", "Z")

    @staticmethod
    def _decode_timestamp(value: Optional[str]) -> Optional[datetime]:
        if value is None:
            return None
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    @staticmethod
    def _machine_status(value: Union[MachineStatus, str]) -> MachineStatus:
        try:
            status = MachineStatus(value)
        except ValueError as error:
            valid_statuses = ", ".join(
                item.value
                for item in MachineStatus
                if item is not MachineStatus.UNKNOWN
            )
            raise ValueError(
                "invalid machine status; expected one of: {}".format(
                    valid_statuses
                )
            ) from error
        if status is MachineStatus.UNKNOWN:
            raise ValueError("UNKNOWN is only used before the first status update")
        return status

    def start_work_order(
        self,
        work_order_id: str,
        product_id: str,
        target_quantity: int,
        started_at: Optional[datetime] = None,
    ) -> None:
        work_order_id = self._required_text(work_order_id, "work_order_id")
        product_id = self._required_text(product_id, "product_id")
        if (
            isinstance(target_quantity, bool)
            or not isinstance(target_quantity, int)
            or target_quantity <= 0
        ):
            raise ValueError("target_quantity must be a positive integer")

        timestamp = self._encode_timestamp(self._timestamp(started_at))
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            active_order = connection.execute(
                "SELECT work_order_id FROM work_orders WHERE status = 'ACTIVE'"
            ).fetchone()
            if active_order is not None:
                raise ValueError(
                    "work order {} is still active".format(
                        active_order["work_order_id"]
                    )
                )
            existing_order = connection.execute(
                "SELECT 1 FROM work_orders WHERE work_order_id = ?",
                (work_order_id,),
            ).fetchone()
            if existing_order is not None:
                raise ValueError("work_order_id already exists")
            connection.execute(
                """
                INSERT INTO work_orders (
                    work_order_id, product_id, target_quantity, status, started_at
                ) VALUES (?, ?, ?, 'ACTIVE', ?)
                """,
                (work_order_id, product_id, target_quantity, timestamp),
            )

    def complete_work_order(
        self,
        work_order_id: str,
        completed_at: Optional[datetime] = None,
    ) -> None:
        work_order_id = self._required_text(work_order_id, "work_order_id")
        timestamp = self._timestamp(completed_at)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            work_order = connection.execute(
                """
                SELECT started_at, status
                FROM work_orders
                WHERE work_order_id = ?
                """,
                (work_order_id,),
            ).fetchone()
            if work_order is None:
                raise LookupError("work order not found")
            if work_order["status"] != "ACTIVE":
                raise ValueError("work order is not active")
            started_at = self._decode_timestamp(work_order["started_at"])
            if timestamp < started_at:
                raise ValueError("completion time cannot precede work order start")
            connection.execute(
                """
                UPDATE work_orders
                SET status = 'COMPLETED', closed_at = ?
                WHERE work_order_id = ?
                """,
                (self._encode_timestamp(timestamp), work_order_id),
            )

    def set_machine_status(
        self,
        status: Union[MachineStatus, str],
        changed_at: Optional[datetime] = None,
    ) -> MachineStatusChange:
        status = self._machine_status(status)
        timestamp = self._timestamp(changed_at)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                """
                SELECT status, changed_at
                FROM machine_status_changes
                ORDER BY change_id DESC
                LIMIT 1
                """
            ).fetchone()
            if current is not None:
                current_status = MachineStatus(current["status"])
                current_timestamp = self._decode_timestamp(current["changed_at"])
                if timestamp < current_timestamp:
                    raise ValueError("status change time cannot move backwards")
                if current_status is status:
                    return MachineStatusChange(current_status, current_timestamp)
            connection.execute(
                """
                INSERT INTO machine_status_changes (status, changed_at)
                VALUES (?, ?)
                """,
                (status.value, self._encode_timestamp(timestamp)),
            )
        return MachineStatusChange(status, timestamp)

    def record_object_event(
        self,
        product_id: str,
        event_id: Optional[str] = None,
        detected_at: Optional[datetime] = None,
        confidence: Optional[float] = None,
        length_estimate_mm: Optional[float] = None,
        width_estimate_mm: Optional[float] = None,
        measurement_method: Optional[str] = None,
    ) -> ObjectEvent:
        product_id = self._required_text(product_id, "product_id")
        event_id = self._required_text(
            str(uuid.uuid4()) if event_id is None else event_id,
            "event_id",
        )
        timestamp = self._timestamp(detected_at)
        if confidence is not None:
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence)
                or not 0.0 <= confidence <= 1.0
            ):
                raise ValueError("confidence must be a finite value from 0 to 1")
            confidence = float(confidence)

        dimensions = (length_estimate_mm, width_estimate_mm)
        if any(value is not None for value in dimensions):
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0.0
                for value in dimensions
            ):
                raise ValueError(
                    "length and width estimates must both be finite positive values"
                )
            if not isinstance(measurement_method, str) or not measurement_method.strip():
                raise ValueError(
                    "measurement_method is required when dimension estimates are set"
                )
            length_estimate_mm = float(length_estimate_mm)
            width_estimate_mm = float(width_estimate_mm)
            measurement_method = measurement_method.strip()
        elif measurement_method is not None:
            raise ValueError(
                "measurement_method requires length and width estimates"
            )

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            work_order = connection.execute(
                """
                SELECT work_order_id, product_id, started_at
                FROM work_orders
                WHERE status = 'ACTIVE'
                """
            ).fetchone()
            if work_order is None:
                raise ValueError("cannot record an object without an active work order")
            if product_id != work_order["product_id"]:
                raise ValueError(
                    "detected product_id does not match the active work order"
                )
            started_at = self._decode_timestamp(work_order["started_at"])
            if timestamp < started_at:
                raise ValueError("object event time cannot precede work order start")
            existing_event = connection.execute(
                "SELECT 1 FROM object_events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            if existing_event is not None:
                raise ValueError("event_id already exists")
            connection.execute(
                """
                INSERT INTO object_events (
                    event_id, work_order_id, product_id, detected_at, confidence,
                    length_estimate_mm, width_estimate_mm, measurement_method
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    work_order["work_order_id"],
                    product_id,
                    self._encode_timestamp(timestamp),
                    confidence,
                    length_estimate_mm,
                    width_estimate_mm,
                    measurement_method,
                ),
            )

        return ObjectEvent(
            event_id=event_id,
            work_order_id=work_order["work_order_id"],
            product_id=product_id,
            detected_at=timestamp,
            confidence=confidence,
            length_estimate_mm=length_estimate_mm,
            width_estimate_mm=width_estimate_mm,
            measurement_method=measurement_method,
        )

    def get_work_order_metrics(
        self,
        work_order_id: Optional[str] = None,
        observed_at: Optional[datetime] = None,
    ) -> WorkOrderMetrics:
        timestamp = self._timestamp(observed_at)
        with self._connection() as connection:
            if work_order_id is None:
                work_order = connection.execute(
                    """
                    SELECT *
                    FROM work_orders
                    WHERE status = 'ACTIVE'
                    """
                ).fetchone()
            else:
                work_order_id = self._required_text(
                    work_order_id,
                    "work_order_id",
                )
                work_order = connection.execute(
                    """
                    SELECT *
                    FROM work_orders
                    WHERE work_order_id = ?
                    """,
                    (work_order_id,),
                ).fetchone()
            if work_order is None:
                raise LookupError("work order not found")

            started_at = self._decode_timestamp(work_order["started_at"])
            if timestamp < started_at:
                raise ValueError("observation time cannot precede work order start")
            gross_output = connection.execute(
                """
                SELECT COUNT(*) AS total
                FROM object_events
                WHERE work_order_id = ?
                """,
                (work_order["work_order_id"],),
            ).fetchone()["total"]
            latest_status = connection.execute(
                """
                SELECT status, changed_at
                FROM machine_status_changes
                ORDER BY change_id DESC
                LIMIT 1
                """
            ).fetchone()

        observation_minutes = (timestamp - started_at).total_seconds() / 60.0
        production_rate = (
            gross_output / observation_minutes
            if observation_minutes > 0.0
            else 0.0
        )
        remaining = max(0, work_order["target_quantity"] - gross_output)
        eta_minutes = (
            remaining / production_rate
            if production_rate > 0.0
            else None
        )

        return WorkOrderMetrics(
            work_order_id=work_order["work_order_id"],
            product_id=work_order["product_id"],
            target_quantity=work_order["target_quantity"],
            gross_output=gross_output,
            remaining=remaining,
            progress_percent=(
                gross_output / work_order["target_quantity"] * 100.0
            ),
            observation_minutes=observation_minutes,
            production_rate_per_minute=production_rate,
            eta_minutes=eta_minutes,
            status=work_order["status"],
            started_at=started_at,
            closed_at=self._decode_timestamp(work_order["closed_at"]),
            machine_status=(
                MachineStatus(latest_status["status"])
                if latest_status is not None
                else MachineStatus.UNKNOWN
            ),
            machine_status_changed_at=(
                self._decode_timestamp(latest_status["changed_at"])
                if latest_status is not None
                else None
            ),
        )

    def get_object_events(self, work_order_id: str) -> list[ObjectEvent]:
        work_order_id = self._required_text(work_order_id, "work_order_id")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT event_id, work_order_id, product_id, detected_at, confidence,
                       length_estimate_mm, width_estimate_mm, measurement_method
                FROM object_events
                WHERE work_order_id = ?
                ORDER BY detected_at, event_id
                """,
                (work_order_id,),
            ).fetchall()

        return [
            ObjectEvent(
                event_id=row["event_id"],
                work_order_id=row["work_order_id"],
                product_id=row["product_id"],
                detected_at=self._decode_timestamp(row["detected_at"]),
                confidence=row["confidence"],
                length_estimate_mm=row["length_estimate_mm"],
                width_estimate_mm=row["width_estimate_mm"],
                measurement_method=row["measurement_method"],
            )
            for row in rows
        ]

    def get_machine_status_history(self) -> list[MachineStatusChange]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT status, changed_at
                FROM machine_status_changes
                ORDER BY change_id
                """
            ).fetchall()

        return [
            MachineStatusChange(
                status=MachineStatus(row["status"]),
                changed_at=self._decode_timestamp(row["changed_at"]),
            )
            for row in rows
        ]

    def set_mandor_command_status(
        self,
        status: str,
        pwm: int,
        changed_at: Optional[datetime] = None,
    ) -> MandorCommandStatus:
        if status not in ("NORMAL", "WARNING", "KRITIS"):
            raise ValueError("Mandor status must be NORMAL, WARNING, or KRITIS")
        expected_pwm = {
            "NORMAL": 255,
            "WARNING": 220,
            "KRITIS": 0,
        }[status]
        if isinstance(pwm, bool) or not isinstance(pwm, int) or pwm != expected_pwm:
            raise ValueError(
                "PWM {} does not match Mandor status {} (expected {})".format(
                    pwm,
                    status,
                    expected_pwm,
                )
            )
        timestamp = self._timestamp(changed_at)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                """
                SELECT status, pwm, changed_at
                FROM mandor_command_status_changes
                ORDER BY change_id DESC
                LIMIT 1
                """
            ).fetchone()
            if current is not None:
                current_timestamp = self._decode_timestamp(current["changed_at"])
                if timestamp < current_timestamp:
                    raise ValueError(
                        "Mandor status change time cannot move backwards"
                    )
                if current["status"] == status and current["pwm"] == pwm:
                    return MandorCommandStatus(
                        status=current["status"],
                        pwm=current["pwm"],
                        changed_at=current_timestamp,
                        changed=False,
                    )
            connection.execute(
                """
                INSERT INTO mandor_command_status_changes (status, pwm, changed_at)
                VALUES (?, ?, ?)
                """,
                (status, pwm, self._encode_timestamp(timestamp)),
            )
        return MandorCommandStatus(status, pwm, timestamp)

    def get_mandor_command_status_history(self) -> list[MandorCommandStatus]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT status, pwm, changed_at
                FROM mandor_command_status_changes
                ORDER BY change_id
                """
            ).fetchall()
        return [
            MandorCommandStatus(
                status=row["status"],
                pwm=row["pwm"],
                changed_at=self._decode_timestamp(row["changed_at"]),
            )
            for row in rows
        ]
