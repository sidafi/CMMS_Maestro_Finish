from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import numpy as np
import pickle
import tflite_runtime.interpreter as tflite


# ============================================================
# KONFIGURASI
# ============================================================

MODEL_FILE = str(ROOT / "models/sensor/model_mandor_quant_edgetpu.tflite")
SCALER_FILE = str(ROOT / "models/sensor/scaler_coral.pkl")

NAMA_KELAS = {
    0: "NORMAL",
    1: "WARNING",
    2: "KRITIS"
}

PWM_KELAS = {
    0: 255,
    1: 130,
    2: 0
}


# ============================================================
# LOAD SCALER
# ============================================================

with open(SCALER_FILE, "rb") as f:
    scaler = pickle.load(f)


# ============================================================
# LOAD CORAL TPU
# ============================================================

print("=" * 60)
print("MANDOR AI - UJI DATA BARU")
print("=" * 60)

print("\nMemuat Coral TPU...")

interpreter = tflite.Interpreter(
    model_path=MODEL_FILE,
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

print("Coral TPU berhasil digunakan.")


# ============================================================
# FUNGSI PREDIKSI
# ============================================================

def prediksi_mandor(arus, suhu, rpm, getaran):

    # Data harus urut sesuai model:
    # arus, suhu, rpm, getaran

    data = np.array([
        [arus, suhu, rpm, getaran]
    ], dtype=np.float32)

    # StandardScaler
    data_scaled = scaler.transform(data)

    # FLOAT -> INT8
    data_int8 = np.round(
        data_scaled / input_scale + input_zero
    ).clip(-128, 127).astype(np.int8)

    interpreter.set_tensor(
        input_index,
        data_int8
    )

    interpreter.invoke()

    # Ambil output INT8
    output_int8 = interpreter.get_tensor(
        output_index
    )[0]

    # INT8 -> FLOAT
    output_float = (
        output_int8.astype(np.float32)
        - output_zero
    ) * output_scale

    # Cari kelas dengan nilai terbesar
    kelas = int(np.argmax(output_float))

    confidence = float(
        output_float[kelas]
    )

    return (
        data_scaled[0],
        data_int8[0],
        output_int8,
        output_float,
        kelas,
        confidence
    )


# ============================================================
# LOOP INPUT USER
# ============================================================

while True:

    print("\n" + "=" * 60)
    print("MASUKKAN DATA KONDISI MESIN")
    print("=" * 60)

    print("Ketik 'q' pada Arus untuk keluar.")

    try:

        arus_input = input("\nArus (A)       : ")

        if arus_input.lower() == "q":
            break

        arus = float(arus_input)
        suhu = float(input("Suhu (°C)      : "))
        rpm = float(input("RPM            : "))
        getaran = float(input("Getaran        : "))

        (
            data_scaled,
            data_int8,
            output_int8,
            output_float,
            kelas,
            confidence
        ) = prediksi_mandor(
            arus,
            suhu,
            rpm,
            getaran
        )

        # ====================================================
        # HASIL
        # ====================================================

        print("\n" + "=" * 60)
        print("HASIL AI MANDOR")
        print("=" * 60)

        print(f"Arus      : {arus:.3f} A")
        print(f"Suhu      : {suhu:.2f} °C")
        print(f"RPM       : {rpm:.2f}")
        print(f"Getaran   : {getaran:.3f}")

        print("\n--- Setelah StandardScaler ---")

        print(f"Arus      : {data_scaled[0]:.4f}")
        print(f"Suhu      : {data_scaled[1]:.4f}")
        print(f"RPM       : {data_scaled[2]:.4f}")
        print(f"Getaran   : {data_scaled[3]:.4f}")

        print("\n--- Input INT8 ke Coral ---")

        print(data_int8)

        print("\n--- Output INT8 Coral ---")

        print(output_int8)

        print("\n--- Output AI ---")

        print(f"NORMAL    : {output_float[0] * 100:.2f}%")
        print(f"WARNING   : {output_float[1] * 100:.2f}%")
        print(f"KRITIS    : {output_float[2] * 100:.2f}%")

        print("\n" + "-" * 60)

        print(
            f"HASIL AKHIR : {NAMA_KELAS[kelas]}"
        )

        print(
            f"CONFIDENCE  : {confidence * 100:.2f}%"
        )

        print(
            f"PWM         : {PWM_KELAS[kelas]}"
        )

        if kelas == 0:
            print("AKSI        : MOTOR FULL SPEED")

        elif kelas == 1:
            print("AKSI        : MOTOR DIPERLAMBAT")

        elif kelas == 2:
            print("AKSI        : MOTOR BERHENTI")

        print("=" * 60)

    except ValueError:
        print("\nInput tidak valid. Masukkan angka.")


print("\nProgram selesai.")