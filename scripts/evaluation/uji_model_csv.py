from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
import tflite_runtime.interpreter as tflite


# ============================================================
# 1. LOAD DATA CSV
# ============================================================

def load_data(filename, label):
    df = pd.read_csv(filename, header=None)

    # 4 fitur yang digunakan model
    data = df.iloc[:, [2, 3, 5, 6]].copy()
    data.columns = ['arus', 'suhu', 'rpm', 'getaran']

    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors='coerce')

    data = data.dropna()

    data['label'] = label

    return data


normal = load_data(str(ROOT / "data/sensor/Data_Normal.csv"), 0)
warning = load_data(str(ROOT / "data/sensor/Data_Warning.csv"), 1)
kritis = load_data(str(ROOT / "data/sensor/Data_Kritis.csv"), 2)

df = pd.concat(
    [normal, warning, kritis],
    ignore_index=True
)

print("=" * 60)
print("JUMLAH DATA")
print("=" * 60)

print("NORMAL :", len(normal))
print("WARNING:", len(warning))
print("KRITIS :", len(kritis))
print("TOTAL  :", len(df))


# ============================================================
# 2. LOAD SCALER
# ============================================================

with open(str(ROOT / "models/sensor/scaler_coral.pkl"), 'rb') as f:
    scaler = pickle.load(f)


# ============================================================
# 3. LOAD MODEL CORAL
# ============================================================

interpreter = tflite.Interpreter(
    model_path=str(ROOT / "models/sensor/model_mandor_quant_edgetpu.tflite"),
    experimental_delegates=[
        tflite.load_delegate('edgetpu.dll')
    ]
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_index = input_details[0]['index']
output_index = output_details[0]['index']

input_scale, input_zero = input_details[0]['quantization']
output_scale, output_zero = output_details[0]['quantization']


# ============================================================
# 4. PREDIKSI
# ============================================================

X = df[['arus', 'suhu', 'rpm', 'getaran']].values
y_true = df['label'].values

# StandardScaler
X_scaled = scaler.transform(X)

predictions = []
confidence_list = []

for x in X_scaled:

    # Quantize FLOAT -> INT8
    x_int8 = np.round(
        x / input_scale + input_zero
    ).astype(np.int8)

    x_int8 = x_int8.reshape(1, 4)

    interpreter.set_tensor(
        input_index,
        x_int8
    )

    interpreter.invoke()

    output_int8 = interpreter.get_tensor(
        output_index
    )[0]

    # INT8 -> FLOAT
    output_float = (
        output_int8.astype(np.float32)
        - output_zero
    ) * output_scale

    predicted_class = int(
        np.argmax(output_float)
    )

    confidence = float(
        np.max(output_float)
    )

    predictions.append(predicted_class)
    confidence_list.append(confidence)


# ============================================================
# 5. HASIL EVALUASI
# ============================================================

y_pred = np.array(predictions)


print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2]
)

print("\n                 PREDIKSI")
print("              NORMAL WARNING KRITIS")
print(
    f"NORMAL      {cm[0][0]:7d} {cm[0][1]:7d} {cm[0][2]:7d}"
)
print(
    f"WARNING     {cm[1][0]:7d} {cm[1][1]:7d} {cm[1][2]:7d}"
)
print(
    f"KRITIS      {cm[2][0]:7d} {cm[2][1]:7d} {cm[2][2]:7d}"
)


# ============================================================
# 6. ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

print("\n" + "=" * 60)
print("ACCURACY")
print("=" * 60)

print(f"Accuracy = {accuracy * 100:.2f}%")


# ============================================================
# 7. PRECISION / RECALL / F1
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            'NORMAL',
            'WARNING',
            'KRITIS'
        ],
        digits=4
    )
)


# ============================================================
# 8. DISTRIBUSI PREDIKSI
# ============================================================

print("=" * 60)
print("DISTRIBUSI HASIL PREDIKSI")
print("=" * 60)

print(
    "Prediksi NORMAL :",
    np.sum(y_pred == 0)
)

print(
    "Prediksi WARNING:",
    np.sum(y_pred == 1)
)

print(
    "Prediksi KRITIS :",
    np.sum(y_pred == 2)
)


# ============================================================
# 9. RATA-RATA CONFIDENCE
# ============================================================

print("\n" + "=" * 60)
print("CONFIDENCE")
print("=" * 60)

print(
    f"Rata-rata confidence: "
    f"{np.mean(confidence_list) * 100:.2f}%"
)


# ============================================================
# 10. SELESAI
# ============================================================

print("\n" + "=" * 60)
print("PENGUJIAN SELESAI")
print("=" * 60)