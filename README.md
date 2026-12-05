# MAESTRO

Computer vision and MES extension for the existing MANDOR controller.

## Struktur folder

```text
mandor_live.py        Controller sensor + MQTT (jalankan dari root)
mes/                  Pencatatan produksi (SQLite), status, display bridge
vision/               Kalibrasi dan live CV
tests/                Unit test
firmware_display/     Sketch display ESP32-S3
models/sensor/        Model dan scaler klasifikasi sensor
models/vision/        Model deteksi SKU
data/sensor/          CSV sensor untuk training
data/vision/          Kalibrasi bidang belt
data/*.sqlite3        Database MES
dataset/              Foto objek (mentah, review, anotasi, zip)
scripts/training/     Training, konversi, perekaman data
scripts/evaluation/   Uji akurasi dan sensitivitas
scripts/diagnostics/  Cek Coral / Edge TPU
notebooks/            Notebook Jupyter
reports/              Hasil training dan evaluasi
docs/                 Dokumen acuan (tabel SKU)
logs/                 Log
archive/              Versi lama mandor_live dan backup
```

## Windows Coral environment

Use 64-bit Python 3.9. The `env_coral` virtual environment is local and ignored by Git.

```powershell
py -3.9 -m venv env_coral
.\env_coral\Scripts\python.exe -m pip install --upgrade pip
.\env_coral\Scripts\python.exe -m pip install -r requirements-coral.txt
.\env_coral\Scripts\python.exe -m pip install --extra-index-url https://google-coral.github.io/py-repo/ "pycoral~=2.0"
```

The PyCoral install supplies Coral's Windows-compatible `tflite-runtime`.
`mandor_live.py` prefers that runtime when available; without it, TensorFlow
may be selected instead and Edge TPU delegate initialization can fail for
compiled models. The Edge TPU runtime/driver must also be installed in Windows,
and `edgetpu.dll` must be available at the configured path.

Run the live application with:

```powershell
.\env_coral\Scripts\python.exe mandor_live.py
```

If Edge TPU delegate initialization crashes before the application starts,
run temporarily with the CPU TFLite fallback:

```powershell
.\env_coral\Scripts\python.exe -u .\mandor_live.py --cpu-only
```

This skips Edge TPU initialization and runs inference on the CPU. It still
connects to MQTT and may issue the configured motor commands when sensor
messages arrive, so supervise the conveyor and hardware as usual. Omit
`--cpu-only` only after Coral delegate initialization has been independently
verified again.

The app uses TensorFlow Lite as its Windows CPU fallback when `tflite_runtime` is unavailable. Edge TPU acceleration still requires the Windows Coral runtime/driver, `edgetpu.dll` at the path configured in `mandor_live.py`, and a connected Coral USB device. Without those, inference falls back to the CPU model.

## MES production tracking

The `mes` package adds a SQLite-backed production tracking core without
changing the existing MQTT/Coral application flow. It records one active work
order at a time, SKU-matched object events, and timestamped machine-status
changes. It uses only the Python standard library.

```python
from mes import MachineStatus, ProductionTracker

tracker = ProductionTracker("data/maestro_mes.sqlite3")
tracker.start_work_order("WO-2026-001", "SKU-001", 250)
tracker.set_machine_status(MachineStatus.RUNNING)

# Call once per unique, accepted object crossing the production counting point.
tracker.record_object_event(
    "SKU-001",
    event_id="camera-track-unique-id",
    confidence=0.97,
)

metrics = tracker.get_work_order_metrics()
print(metrics.gross_output, metrics.remaining, metrics.progress_percent)
print(metrics.production_rate_per_minute, metrics.eta_minutes)
```

Progress is `Gross Output / Target x 100%`; remaining quantity is
`max(0, Target - Gross Output)`. Production rate and ETA use elapsed
wall-clock minutes from work-order start, not machine-running time. If no
production rate can yet be calculated, ETA is `None`. Work orders are closed
explicitly with `complete_work_order`; reaching the target does not silently
stop counting. Timestamps are stored in UTC. The vision pipeline must identify
the product and emit exactly one event per object crossing the counting point;
the live prototype below performs detection and virtual-line crossing events.
Model training and production-grade dimension measurement are not included.

### Planar calibration prototype from a known-size SKU

A printed ArUco/checkerboard is not mandatory for an initial planar
calibration. A rectangular SKU with independently measured dimensions can be
used as the reference on the belt plane. This prototype asks the operator to
click its four outer corners and saves an image-to-millimeter perspective
transform. It does not measure object height, correct lens distortion, or
independently validate the reference dimensions.

Use a clear image in which the whole reference object is flat and visible. The
first clicked edge must correspond to the length supplied on the command line:

```powershell
.\env_coral\Scripts\python.exe .\vision\calibrate_plane.py `
  --archive ".\dataset\dataset foto objek.zip" `
  --image "WIN_20261012_20_23_28_Pro.jpg" `
  --reference-sku "SKU-001" `
  --length-mm 135 `
  --width-mm 103 `
  --output ".\data\vision\belt_plane_calibration.json"
```

Click the four outer corners in order around the object perimeter, starting
with either end of its known-length edge. Press Enter to save, Backspace to
undo a point, R to restart, or Esc to cancel. The calibration applies only to
the same fixed camera geometry, frame crop, and image resolution. Validate it
against other independently measured objects at different belt positions
before using measurements for production quality or MES decisions.

Use `vision\validate_plane.py` with the existing calibration JSON to check
known-size objects. It reports measured dimensions and errors without
overwriting the calibration. Measure each physical reference with a ruler or
caliper first; spreadsheet nominal dimensions are provisional comparison
values.

### Live five-SKU CV-to-MES prototype

The live prototype uses `models/vision/best.pt`, verifies that class IDs 0-4 map to
SKU-001 through SKU-005, ignores any extra class, and uses ByteTrack IDs to
record one event when an object crosses a configurable virtual line. Class
labels are stabilized by a 3-of-5 detection vote per track, so an isolated
single-frame class change does not create a MES event. Only stable labels
matching the active work order's SKU increment its gross output.
The work order is created if none is active, or resumed only when its ID,
SKU, and target all match. An existing different active work order is an
error; the prototype will not replace it.

The controller sends KRITIS/PWM 0 immediately on a transition into KRITIS,
and does not republish it on every sensor sample while KRITIS remains stable.
If MQTT publish fails, the next KRITIS sample retries.

Run from the project root, selecting the SKU and target for the work order:

```powershell
.\env_coral\Scripts\python.exe -m vision.live_mes `
  --work-order-id "WO-2026-001" `
  --product-id "SKU-001" `
  --target-quantity 250 `
  --source 1 `
  --line-axis y `
  --line-position 0.5 `
  --direction positive
```

Use `--source 0` if the camera is index 0. Place the virtual line across the
conveyor path and choose the axis/direction that match the observed object
travel; an event is recorded only after the same tracked object crosses it.
Press Q or Esc to stop. The prototype does not update machine status because
the camera process cannot determine whether the physical conveyor is running;
MAESTRO's status/PWM command is recorded separately by the read-only MQTT
subscriber below. The command status is not a hardware acknowledgment.

In a second PowerShell window, start the MES subscriber to record status
changes published by the existing controller. Its default broker and topic
match `mandor_live.py`. It only subscribes; it does not publish control
commands. The Python filename, model filenames, and MQTT topic/payload remain
unchanged for compatibility; the displayed product name is MAESTRO.

```powershell
.\env_coral\Scripts\python.exe -m mes.mqtt_status `
  --database ".\data\maestro_mes.sqlite3"
```

Keep it running alongside the CV process. It stores only status transitions
from `mesin/kontrol/perintah` (`NORMAL`/255, `WARNING`/220, `KRITIS`/0).
Because the controller command is non-retained, the database remains
without a current command status until MAESTRO next publishes one; this is
reported as "not received", not silently treated as RUNNING. The shared
public MQTT broker is used by the existing project configuration.

The frame resolution must exactly match `image_size_px` in the saved
calibration to calculate dimensions. With the current calibration this is
1920x1080. If the webcam supplies a different resolution or crop, detections
and MES events still run but dimension estimates are disabled. When enabled,
the shown and stored long/short dimensions are estimates from an axis-aligned
detection bounding box projected through the homography, not precise object
edges. They are not used for OK/REJECT decisions. Calibrate/validate further
and test on a moving conveyor before using measurements for production quality
decisions.

After a camera run, inspect the saved work-order result without modifying it:

```powershell
.\env_coral\Scripts\python.exe -m mes.report `
  --database ".\data\maestro_mes.sqlite3" `
  --work-order-id "WO-CV-TEST-20261014-01" `
  --show-events
```

### Read-only ESP32 display bridge

`mes.display_bridge` subscribes to the existing sensor and controller-command
topics, stores command-status transitions in the MES database, and publishes a
read-only display snapshot to `polman/maestro/data`. It never publishes to the
motor-control topic. Run it alongside the MAESTRO controller and CV process:

```powershell
.\env_coral\Scripts\python.exe -m mes.display_bridge `
  --database ".\data\maestro_mes.sqlite3"
```

The display payload uses the screen firmware's current flat field names for
sensors and work-order values, plus `schema_version`, freshness, and explicit
controller-command fields. Missing measurements (including batch, line,
operator, good/defect counts, running/downtime, standard rate, and OEE) are
JSON `null`, not fabricated zeroes. Sensor values become `null` when no valid
reading has arrived in the last three seconds. The work-order production rate
is gross output divided by elapsed wall-clock time; it is not productive
machine speed and must not be used as a standard-rate comparison.

The original SquareLine ZIP still contains its unmodified parser, which
substitutes zero for missing fields and calculates status/OEE locally. Use the
patched working copy below with this bridge. The target screen remains
read-only in this phase; start the work order through the existing MES/CV
workflow. This bridge is for the existing shared, unauthenticated MQTT broker
prototype only; do not use it for production data or motor control.

### Read-only display firmware working copy

The display sketch and its SquareLine export are available in
`firmware_display/program_esp32display`. The original ZIP is left untouched.
The working sketch subscribes only to `polman/maestro/data`; it does not
publish to either sensor or motor-control topics. It validates schema version
1, maps missing or stale measurements to `N/A`, shows controller commands
separately from physical machine feedback, and hides unsupported machine/OEE
gauges. Target editing is hidden in this phase because target quantity comes
from the active MES work order. The generated demo curves were cleared; live
chart history is not wired yet, so charts remain empty rather than showing
fabricated readings.

Open the `firmware_display/program_esp32display` folder as the sketch in
Arduino IDE, preserving its generated UI files. Before flashing, set Wi-Fi
credentials locally and start the display bridge with the same MES database
used by the vision process. A valid active work order is needed for MES fields
to appear. The sketch initializes Serial at 115200 baud and prints Wi-Fi,
MQTT subscription, and received-snapshot diagnostics without printing the
Wi-Fi password. Set the Arduino IDE Serial Monitor to 115200 baud. The display
firmware was not compiled or flashed in this environment because the Arduino
CLI, LVGL, display, and touch build toolchain are unavailable here; verify
compilation and screen layout on the actual ESP32-S3 before using it.

Run the focused MES tests from the project root:

```powershell
.\env_coral\Scripts\python.exe -m unittest discover -s tests -v
```
