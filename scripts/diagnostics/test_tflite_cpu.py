from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import pickle
import numpy as np
import tflite_runtime.interpreter as tflite

MODEL = str(ROOT / "models/sensor/model_mandor_quant.tflite")
SCALER = str(ROOT / "models/sensor/scaler_coral.pkl")

CLASS_NAMES = ["NORMAL", "WARNING", "KRITIS"]

print("=" * 70)
print("TEST TFLITE INT8 - CPU")
print("=" * 70)

with open(SCALER, "rb") as f:
    scaler = pickle.load(f)

interpreter = tflite.Interpreter(
    model_path=MODEL
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_index = input_details[0]["index"]
output_index = output_details[0]["index"]

input_scale, input_zero = input_details[0]["quantization"]
output_scale, output_zero = output_details[0]["quantization"]

print()
print("Input quantization:")
print("Scale     :", input_scale)
print("Zero Point:", input_zero)

print()
print("Output quantization:")
print("Scale     :", output_scale)
print("Zero Point:", output_zero)


def predict(arus, suhu, rpm, getaran):

    X = np.array(
        [[arus, suhu, rpm, getaran]],
        dtype=np.float32
    )

    # Scaling yang sama dengan model H5
    X_scaled = scaler.transform(X)

    # Quantization INT8
    X_int8 = np.round(
        X_scaled / input_scale + input_zero
    ).astype(np.int8)

    interpreter.set_tensor(
        input_index,
        X_int8
    )

    interpreter.invoke()

    output_int8 = interpreter.get_tensor(
        output_index
    )

    # Dequantization
    output = (
        output_int8.astype(np.float32) - output_zero
    ) * output_scale

    index = np.argmax(output)

    print()
    print("-" * 70)
    print(
        f"Input    : "
        f"{arus} A | "
        f"{suhu} C | "
        f"{rpm} RPM | "
        f"{getaran}"
    )
    print("INT8     :", X_int8[0])
    print("Output   :", output[0])
    print("Prediksi :", CLASS_NAMES[index])
    print("-" * 70)


# ==========================================================
# TEST 1
# ==========================================================

predict(
    0.40,
    34.0,
    45.0,
    10.0
)

# ==========================================================
# TEST 2
# ==========================================================

predict(
    0.40,
    37.5,
    40.0,
    9.0
)

# ==========================================================
# TEST 3
# ==========================================================

predict(
    0.80,
    42.0,
    20.0,
    5.5
)

# ==========================================================
# TEST 4 - STARTUP
# ==========================================================

predict(
    0.14,
    26.5,
    0.0,
    8.34
)

print()
print("=" * 70)
print("TEST SELESAI")
print("=" * 70)