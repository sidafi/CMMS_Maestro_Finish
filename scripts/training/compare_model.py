from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import pickle
import numpy as np
import tensorflow as tf

MODEL_H5 = str(ROOT / "models/sensor/model_mandor.h5")
SCALER_FILE = str(ROOT / "models/sensor/scaler_coral.pkl")

CLASS_NAMES = ["NORMAL", "WARNING", "KRITIS"]

print("=" * 80)
print("PERBANDINGAN MODEL H5")
print("=" * 80)

# ==========================================================
# LOAD MODEL H5
# ==========================================================

model = tf.keras.models.load_model(MODEL_H5)

with open(SCALER_FILE, "rb") as f:
    scaler = pickle.load(f)

print("[OK] Model H5 dan scaler berhasil dimuat")


# ==========================================================
# PREDIKSI H5
# ==========================================================

def predict_h5(arus, suhu, rpm, getaran):

    X = np.array(
        [[arus, suhu, rpm, getaran]],
        dtype=np.float32
    )

    X_scaled = scaler.transform(X)

    pred = model.predict(
        X_scaled,
        verbose=0
    )[0]

    index = np.argmax(pred)

    return CLASS_NAMES[index], pred


# ==========================================================
# TEST
# ==========================================================

tests = [
    ("NORMAL", 0.40, 34.0, 45.0, 10.0),
    ("WARNING", 0.40, 37.5, 40.0, 9.0),
    ("KRITIS", 0.80, 42.0, 20.0, 5.5),
    ("STARTUP", 0.14, 26.5, 0.0, 8.34),
    ("STARTUP DINGIN", 0.20, 27.0, 2.0, 9.5),
    ("STARTUP BERPUTAR", 0.25, 30.0, 8.0, 9.5),
]


for nama, arus, suhu, rpm, getaran in tests:

    status, pred = predict_h5(
        arus,
        suhu,
        rpm,
        getaran
    )

    print()
    print("-" * 80)
    print("TEST :", nama)

    print(
        f"Input : "
        f"Arus={arus} A | "
        f"Suhu={suhu} C | "
        f"RPM={rpm} | "
        f"Getaran={getaran}"
    )

    print(
        f"H5   : {status}"
    )

    print(
        f"Skor : "
        f"NORMAL={pred[0]*100:.2f}% | "
        f"WARNING={pred[1]*100:.2f}% | "
        f"KRITIS={pred[2]*100:.2f}%"
    )


print()
print("=" * 80)
print("SELESAI")
print("=" * 80)