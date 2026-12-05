from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import pickle
import numpy as np
import tensorflow as tf

MODEL_FILE = str(ROOT / "models/sensor/model_mandor.h5")
SCALER_FILE = str(ROOT / "models/sensor/scaler_coral.pkl")

CLASS_NAMES = ["NORMAL", "WARNING", "KRITIS"]

print("=" * 70)
print("TEST MODEL MANDOR AI - MODEL BARU")
print("=" * 70)

# ==========================================================
# LOAD MODEL
# ==========================================================
model = tf.keras.models.load_model(MODEL_FILE)

with open(SCALER_FILE, "rb") as f:
    scaler = pickle.load(f)

print("[OK] Model dan scaler berhasil dimuat")


# ==========================================================
# FUNGSI PREDIKSI
# ==========================================================
def predict(arus, suhu, rpm, getaran):

    X = np.array([
        [arus, suhu, rpm, getaran]
    ], dtype=np.float32)

    X_scaled = scaler.transform(X)

    pred = model.predict(X_scaled, verbose=0)[0]

    index = np.argmax(pred)
    status = CLASS_NAMES[index]

    print()
    print(f"Arus     : {arus:.2f} A")
    print(f"Suhu     : {suhu:.2f} °C")
    print(f"RPM      : {rpm:.2f}")
    print(f"Getaran  : {getaran:.2f}")
    print(f"Prediksi : {status}")
    print(f"Skor     : {pred[index] * 100:.2f}%")
    print(
        f"Detail   : "
        f"NORMAL={pred[0]*100:.2f}% | "
        f"WARNING={pred[1]*100:.2f}% | "
        f"KRITIS={pred[2]*100:.2f}%"
    )


# ==========================================================
# TEST 1 - KONDISI NORMAL OPERASI
# ==========================================================
print("\n" + "=" * 70)
print("TEST 1 - NORMAL OPERASI")
print("=" * 70)

predict(
    arus=0.40,
    suhu=34.0,
    rpm=45.0,
    getaran=10.0
)


# ==========================================================
# TEST 2 - WARNING
# ==========================================================
print("\n" + "=" * 70)
print("TEST 2 - WARNING")
print("=" * 70)

predict(
    arus=0.40,
    suhu=37.5,
    rpm=40.0,
    getaran=9.0
)


# ==========================================================
# TEST 3 - KRITIS
# ==========================================================
print("\n" + "=" * 70)
print("TEST 3 - KRITIS")
print("=" * 70)

predict(
    arus=0.80,
    suhu=42.0,
    rpm=20.0,
    getaran=5.5
)


# ==========================================================
# TEST 4 - MASALAH LIVE SEBELUMNYA
# ==========================================================
print("\n" + "=" * 70)
print("TEST 4 - KONDISI LIVE SEBELUMNYA")
print("=" * 70)

predict(
    arus=0.14,
    suhu=26.5,
    rpm=0.0,
    getaran=8.34
)


# ==========================================================
# TEST 5 - STARTUP DINGIN
# ==========================================================
print("\n" + "=" * 70)
print("TEST 5 - STARTUP DINGIN")
print("=" * 70)

predict(
    arus=0.20,
    suhu=27.0,
    rpm=2.0,
    getaran=9.5
)


# ==========================================================
# TEST 6 - STARTUP MULAI BERPUTAR
# ==========================================================
print("\n" + "=" * 70)
print("TEST 6 - STARTUP MULAI BERPUTAR")
print("=" * 70)

predict(
    arus=0.25,
    suhu=30.0,
    rpm=8.0,
    getaran=9.5
)


print("\n" + "=" * 70)
print("TEST SELESAI")
print("=" * 70)