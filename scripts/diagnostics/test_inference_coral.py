from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import numpy as np
import pickle
import tflite_runtime.interpreter as tflite

MODEL = str(ROOT / "models/sensor/model_mandor_quant_edgetpu.tflite")
SCALER = str(ROOT / "models/sensor/scaler_coral.pkl")

# ==========================================================
# LOAD SCALER
# ==========================================================
with open(SCALER, "rb") as f:
    scaler = pickle.load(f)

# ==========================================================
# LOAD CORAL
# ==========================================================
interpreter = tflite.Interpreter(
    model_path=MODEL,
    experimental_delegates=[
        tflite.load_delegate("edgetpu.dll")
    ]
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_index = input_details[0]["index"]
output_index = output_details[0]["index"]

input_scale, input_zero = input_details[0]["quantization"]
output_scale, output_zero = output_details[0]["quantization"]

print("=" * 60)
print(" MANDOR AI - TEST INFERENSI CORAL")
print("=" * 60)

# ==========================================================
# FUNGSI PREDIKSI
# ==========================================================
def prediksi(arus, suhu, rpm, getaran):

    data = np.array(
        [[arus, suhu, rpm, getaran]],
        dtype=np.float32
    )

    # Scaling
    data_scaled = scaler.transform(data)

    # Quantization INT8
    data_int8 = np.round(
        data_scaled / input_scale + input_zero
    ).astype(np.int8)

    interpreter.set_tensor(
        input_index,
        data_int8
    )

    interpreter.invoke()

    output = interpreter.get_tensor(output_index)

    # Dequantization
    output_float = (
        output.astype(np.float32) - output_zero
    ) * output_scale

    kelas = int(np.argmax(output_float[0]))

    nama_status = [
        "NORMAL",
        "WARNING",
        "KRITIS"
    ]

    status = nama_status[kelas]

    print()
    print("-" * 60)
    print(f"Arus     : {arus} A")
    print(f"Suhu     : {suhu} °C")
    print(f"RPM      : {rpm}")
    print(f"Getaran  : {getaran}")
    print(f"Hasil    : {status}")
    print(f"Output   : {output_float[0]}")
    print("-" * 60)

    return status


# ==========================================================
# TEST 1 - NORMAL
# ==========================================================
prediksi(
    0.40,
    34.0,
    45,
    10.0
)

# ==========================================================
# TEST 2 - WARNING
# ==========================================================
prediksi(
    0.40,
    37.5,
    40,
    9.0
)

# ==========================================================
# TEST 3 - KRITIS
# ==========================================================
prediksi(
    0.80,
    42.0,
    20,
    5.5
)

# ==========================================================
# TEST 4 - STARTUP MOTOR
# ==========================================================
prediksi(
    0.14,
    26.5,
    0,
    8.34
)

print()
print("=" * 60)
print(" TEST SELESAI")
print("=" * 60)