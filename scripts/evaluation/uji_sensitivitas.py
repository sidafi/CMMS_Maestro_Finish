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

# Label kelas
NAMA_KELAS = {
    0: "NORMAL",
    1: "WARNING",
    2: "KRITIS"
}

# ============================================================
# LOAD SCALER
# ============================================================

print("=" * 70)
print("       UJI SENSITIVITAS MODEL MANDOR AI + CORAL")
print("=" * 70)

with open(SCALER_FILE, "rb") as f:
    scaler = pickle.load(f)

# ============================================================
# LOAD MODEL + CORAL
# ============================================================

interpreter = tflite.Interpreter(
    model_path=MODEL_FILE,
    experimental_delegates=[
        tflite.load_delegate("edgetpu.dll")
    ]
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_scale, input_zero = input_details[0]["quantization"]
output_scale, output_zero = output_details[0]["quantization"]

print("\nModel berhasil dimuat.")
print("Input :", input_details[0]["shape"], input_details[0]["dtype"])
print("Output:", output_details[0]["shape"], output_details[0]["dtype"])


# ============================================================
# FUNGSI PREDIKSI
# ============================================================

def prediksi(arus, suhu, rpm, getaran):

    data = np.array(
        [[arus, suhu, rpm, getaran]],
        dtype=np.float32
    )

    # StandardScaler
    data_scaled = scaler.transform(data)

    # Quantization ke INT8
    data_int8 = np.round(
        data_scaled / input_scale + input_zero
    ).astype(np.int8)

    # Masukkan ke model
    interpreter.set_tensor(
        input_details[0]["index"],
        data_int8
    )

    interpreter.invoke()

    # Ambil output
    output_int8 = interpreter.get_tensor(
        output_details[0]["index"]
    )[0]

    # Dequantization
    output_float = (
        output_int8.astype(np.float32) - output_zero
    ) * output_scale

    # Karena model menghasilkan softmax
    # gunakan nilai output sebagai probabilitas relatif
    total = np.sum(output_float)

    if total > 0:
        probabilitas = output_float / total
    else:
        probabilitas = np.zeros(3)

    kelas = int(np.argmax(output_float))

    return (
        kelas,
        probabilitas,
        data_scaled[0],
        data_int8[0],
        output_int8
    )


# ============================================================
# FUNGSI CETAK PREDIKSI
# ============================================================

def tampilkan_prediksi(arus, suhu, rpm, getaran):

    kelas, prob, scaled, input_int8, output_int8 = prediksi(
        arus,
        suhu,
        rpm,
        getaran
    )

    print(
        f"{arus:6.3f} A | "
        f"{suhu:6.1f} °C | "
        f"{rpm:6.1f} RPM | "
        f"{getaran:6.2f} | "
        f"{NAMA_KELAS[kelas]:8s}"
    )

    return kelas


# ============================================================
# BASELINE
# ============================================================

baseline = {
    "arus": 0.40,
    "suhu": 34.0,
    "rpm": 45.0,
    "getaran": 10.0
}

print("\n")
print("=" * 70)
print("BASELINE")
print("=" * 70)

print(
    f"Arus    : {baseline['arus']} A\n"
    f"Suhu    : {baseline['suhu']} °C\n"
    f"RPM     : {baseline['rpm']} RPM\n"
    f"Getaran : {baseline['getaran']}"
)

kelas_baseline, _, _, _, _ = prediksi(
    baseline["arus"],
    baseline["suhu"],
    baseline["rpm"],
    baseline["getaran"]
)

print(f"\nSTATUS BASELINE : {NAMA_KELAS[kelas_baseline]}")


# ============================================================
# 1. UJI SENSITIVITAS SUHU
# ============================================================

print("\n")
print("=" * 70)
print("1. UJI SENSITIVITAS SUHU")
print("=" * 70)

print(
    "\nVariabel lain tetap:\n"
    f"Arus    = {baseline['arus']} A\n"
    f"RPM     = {baseline['rpm']} RPM\n"
    f"Getaran = {baseline['getaran']}\n"
)

print("-" * 70)
print("  ARUS  |  SUHU  |   RPM  | GETARAN | STATUS")
print("-" * 70)

suhu_list = [
    32.0,
    33.0,
    34.0,
    35.0,
    35.5,
    35.8,
    35.9,
    36.0,
    36.1,
    36.5,
    37.0,
    37.5,
    38.0,
    38.5,
    38.8,
    38.9,
    39.0,
    40.0,
    41.0,
    42.0,
    43.0,
    44.0,
    45.0
]

hasil_suhu = []

for suhu in suhu_list:

    kelas = tampilkan_prediksi(
        baseline["arus"],
        suhu,
        baseline["rpm"],
        baseline["getaran"]
    )

    hasil_suhu.append(
        (suhu, NAMA_KELAS[kelas])
    )


# ============================================================
# 2. UJI SENSITIVITAS GETARAN
# ============================================================

print("\n")
print("=" * 70)
print("2. UJI SENSITIVITAS GETARAN")
print("=" * 70)

print(
    "\nVariabel lain tetap:\n"
    f"Arus = {baseline['arus']} A\n"
    f"Suhu = {baseline['suhu']} °C\n"
    f"RPM  = {baseline['rpm']} RPM\n"
)

print("-" * 70)
print("  ARUS  |  SUHU  |   RPM  | GETARAN | STATUS")
print("-" * 70)

getaran_list = [
    3.0,
    4.0,
    4.5,
    5.0,
    5.5,
    6.0,
    6.5,
    7.0,
    7.5,
    8.0,
    8.5,
    9.0,
    9.5,
    10.0,
    10.5,
    11.0,
    12.0,
    13.0,
    14.0,
    15.0
]

hasil_getaran = []

for getaran in getaran_list:

    kelas = tampilkan_prediksi(
        baseline["arus"],
        baseline["suhu"],
        baseline["rpm"],
        getaran
    )

    hasil_getaran.append(
        (getaran, NAMA_KELAS[kelas])
    )


# ============================================================
# 3. UJI SENSITIVITAS ARUS
# ============================================================

print("\n")
print("=" * 70)
print("3. UJI SENSITIVITAS ARUS")
print("=" * 70)

print(
    "\nVariabel lain tetap:\n"
    f"Suhu    = {baseline['suhu']} °C\n"
    f"RPM     = {baseline['rpm']} RPM\n"
    f"Getaran = {baseline['getaran']}\n"
)

print("-" * 70)
print("  ARUS  |  SUHU  |   RPM  | GETARAN | STATUS")
print("-" * 70)

arus_list = [
    0.00,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.60,
    0.70,
    0.80,
    1.00,
    1.20,
    1.50,
    2.00,
    2.50
]

hasil_arus = []

for arus in arus_list:

    kelas = tampilkan_prediksi(
        arus,
        baseline["suhu"],
        baseline["rpm"],
        baseline["getaran"]
    )

    hasil_arus.append(
        (arus, NAMA_KELAS[kelas])
    )


# ============================================================
# 4. UJI SENSITIVITAS RPM
# ============================================================

print("\n")
print("=" * 70)
print("4. UJI SENSITIVITAS RPM")
print("=" * 70)

print(
    "\nCATATAN PENTING:\n"
    "RPM TIDAK digunakan sebagai threshold utama.\n"
    "Pengujian ini hanya untuk melihat seberapa sensitif\n"
    "model terhadap perubahan RPM.\n"
)

print(
    f"Arus    = {baseline['arus']} A\n"
    f"Suhu    = {baseline['suhu']} °C\n"
    f"Getaran = {baseline['getaran']}\n"
)

print("-" * 70)
print("  ARUS  |  SUHU  |   RPM  | GETARAN | STATUS")
print("-" * 70)

rpm_list = [
    0,
    5,
    10,
    15,
    20,
    25,
    30,
    35,
    40,
    45,
    50,
    60,
    70,
    80,
    100,
    150,
    200,
    250,
    300,
    350,
    400
]

hasil_rpm = []

for rpm in rpm_list:

    kelas = tampilkan_prediksi(
        baseline["arus"],
        baseline["suhu"],
        rpm,
        baseline["getaran"]
    )

    hasil_rpm.append(
        (rpm, NAMA_KELAS[kelas])
    )


# ============================================================
# ANALISIS PERUBAHAN STATUS
# ============================================================

def analisis_perubahan(nama_variabel, hasil):

    print("\n")
    print("=" * 70)
    print(f"ANALISIS PERUBAHAN STATUS - {nama_variabel}")
    print("=" * 70)

    status_sebelumnya = None

    perubahan = []

    for nilai, status in hasil:

        if status_sebelumnya is not None:

            if status != status_sebelumnya:

                perubahan.append(
                    (
                        nilai,
                        status_sebelumnya,
                        status
                    )
                )

        status_sebelumnya = status

    if len(perubahan) == 0:

        print(
            "\nTidak ditemukan perubahan status "
            "dalam rentang pengujian."
        )

    else:

        print("\nPerubahan status ditemukan:")

        for nilai, sebelum, sesudah in perubahan:

            print(
                f"- {nama_variabel} = {nilai}"
                f" : {sebelum} -> {sesudah}"
            )


# Analisis masing-masing variabel

analisis_perubahan(
    "SUHU",
    hasil_suhu
)

analisis_perubahan(
    "GETARAN",
    hasil_getaran
)

analisis_perubahan(
    "ARUS",
    hasil_arus
)

analisis_perubahan(
    "RPM",
    hasil_rpm
)


# ============================================================
# KESIMPULAN
# ============================================================

print("\n")
print("=" * 70)
print("KESIMPULAN UJI SENSITIVITAS")
print("=" * 70)

print("""
Interpretasi:

1. SUHU
   Digunakan sebagai salah satu indikator utama karena
   pada dataset terdapat pemisahan suhu yang cukup jelas
   antara NORMAL, WARNING, dan KRITIS.

2. GETARAN
   Tetap menjadi fitur penting karena pola getaran berbeda
   antar kelas pada dataset.

3. ARUS
   Digunakan sebagai fitur pendukung.
   Arus tidak boleh dijadikan threshold tunggal karena
   terdapat nilai arus yang sama pada beberapa kelas.

4. RPM
   RPM TIDAK dijadikan threshold utama.
   Sensor optocoupler diketahui kadang membaca dan kadang
   tidak membaca sehingga nilai RPM dapat mengalami anomali.

   RPM tetap diberikan kepada model sebagai salah satu
   dari empat fitur, tetapi hasil pengujian RPM harus
   diperlakukan sebagai analisis sensitivitas, bukan
   aturan keputusan utama.

5. STATUS AI
   Status NORMAL/WARNING/KRITIS merupakan hasil kombinasi:
       - Arus
       - Suhu
       - RPM
       - Getaran

   Oleh karena itu, satu variabel tidak boleh langsung
   dianggap sebagai penyebab tunggal tanpa melakukan
   pengujian sensitivitas.

6. Untuk sistem conveyor:
       NORMAL  -> PWM 255
       WARNING -> PWM 130
       KRITIS  -> PWM 0

   Keputusan akhir tetap berasal dari model AI.
""")

print("=" * 70)
print("UJI SENSITIVITAS SELESAI")
print("=" * 70)

