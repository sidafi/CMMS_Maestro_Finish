from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


import numpy as np
import pickle
import tflite_runtime.interpreter as tflite

# ============================================================
# UJI SENSITIVITAS TAHAP 2
# MANDOR AI + GOOGLE CORAL
#
# Fokus:
# 1. Getaran pada kondisi WARNING
# 2. Arus pada kondisi WARNING
# 3. Getaran pada kondisi KRITIS
# 4. Arus pada kondisi KRITIS
#
# RPM TIDAK dijadikan threshold utama.
# RPM hanya dibuat tetap sebagai variabel kontrol.
# ============================================================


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


# ============================================================
# LOAD SCALER
# ============================================================

print("=" * 75)
print("        UJI SENSITIVITAS TAHAP 2 - MANDOR AI + CORAL")
print("=" * 75)

with open(SCALER_FILE, "rb") as f:
    scaler = pickle.load(f)


# ============================================================
# LOAD MODEL CORAL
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

    # Quantization INT8
    data_int8 = np.round(
        data_scaled / input_scale + input_zero
    ).astype(np.int8)

    # Masukkan data ke Coral
    interpreter.set_tensor(
        input_details[0]["index"],
        data_int8
    )

    interpreter.invoke()

    # Ambil output INT8
    output_int8 = interpreter.get_tensor(
        output_details[0]["index"]
    )[0]

    # Dequantization
    output_float = (
        output_int8.astype(np.float32) - output_zero
    ) * output_scale

    # Kelas dengan nilai output terbesar
    kelas = int(np.argmax(output_float))

    return kelas


# ============================================================
# FUNGSI CETAK BARIS
# ============================================================

def cetak_hasil(arus, suhu, rpm, getaran):

    kelas = prediksi(
        arus,
        suhu,
        rpm,
        getaran
    )

    status = NAMA_KELAS[kelas]

    print(
        f"{arus:6.3f} A | "
        f"{suhu:6.1f} °C | "
        f"{rpm:6.1f} RPM | "
        f"{getaran:6.2f} | "
        f"{status:8s}"
    )

    return status


# ============================================================
# FUNGSI ANALISIS PERUBAHAN
# ============================================================

def analisis_perubahan(nama_variabel, hasil):

    print("\n")
    print("-" * 75)
    print(f"ANALISIS PERUBAHAN STATUS : {nama_variabel}")
    print("-" * 75)

    perubahan = []

    status_sebelumnya = None
    nilai_sebelumnya = None

    for nilai, status in hasil:

        if status_sebelumnya is not None:

            if status != status_sebelumnya:

                perubahan.append(
                    (
                        nilai_sebelumnya,
                        nilai,
                        status_sebelumnya,
                        status
                    )
                )

        status_sebelumnya = status
        nilai_sebelumnya = nilai

    if not perubahan:

        print("Tidak ditemukan perubahan status.")

    else:

        for sebelum_nilai, sesudah_nilai, sebelum, sesudah in perubahan:

            print(
                f"{nama_variabel} "
                f"{sebelum_nilai} -> {sesudah_nilai} : "
                f"{sebelum} -> {sesudah}"
            )

    return perubahan


# ============================================================
# KONDISI KONTROL
# ============================================================

RPM_KONTROL = 45.0


# ============================================================
# ============================================================
# 1. GETARAN PADA KONDISI WARNING
# ============================================================
# ============================================================

print("\n")
print("=" * 75)
print("1. GETARAN PADA KONDISI WARNING")
print("=" * 75)

print("""
Kondisi tetap:
Arus    = 0.40 A
Suhu    = 37.5 °C
RPM     = 45 RPM

Yang diubah:
GETARAN
""")

arus_warning = 0.40
suhu_warning = 37.5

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

print("-" * 75)
print("  ARUS  |  SUHU  |   RPM  | GETARAN | STATUS")
print("-" * 75)

hasil_getaran_warning = []

for getaran in getaran_list:

    status = cetak_hasil(
        arus_warning,
        suhu_warning,
        RPM_KONTROL,
        getaran
    )

    hasil_getaran_warning.append(
        (getaran, status)
    )

perubahan_getaran_warning = analisis_perubahan(
    "GETARAN",
    hasil_getaran_warning
)


# ============================================================
# 2. ARUS PADA KONDISI WARNING
# ============================================================

print("\n")
print("=" * 75)
print("2. ARUS PADA KONDISI WARNING")
print("=" * 75)

print("""
Kondisi tetap:
Suhu    = 37.5 °C
RPM     = 45 RPM
Getaran = 9.0

Yang diubah:
ARUS
""")

suhu_warning = 37.5
getaran_warning = 9.0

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

print("-" * 75)
print("  ARUS  |  SUHU  |   RPM  | GETARAN | STATUS")
print("-" * 75)

hasil_arus_warning = []

for arus in arus_list:

    status = cetak_hasil(
        arus,
        suhu_warning,
        RPM_KONTROL,
        getaran_warning
    )

    hasil_arus_warning.append(
        (arus, status)
    )

perubahan_arus_warning = analisis_perubahan(
    "ARUS",
    hasil_arus_warning
)


# ============================================================
# 3. GETARAN PADA KONDISI KRITIS
# ============================================================

print("\n")
print("=" * 75)
print("3. GETARAN PADA KONDISI KRITIS")
print("=" * 75)

print("""
Kondisi tetap:
Arus    = 0.40 A
Suhu    = 42.0 °C
RPM     = 45 RPM

Yang diubah:
GETARAN
""")

arus_kritis = 0.40
suhu_kritis = 42.0

getaran_list_kritis = [
    3.0,
    3.5,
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
    11.0,
    12.0,
    13.0,
    14.0,
    15.0
]

print("-" * 75)
print("  ARUS  |  SUHU  |   RPM  | GETARAN | STATUS")
print("-" * 75)

hasil_getaran_kritis = []

for getaran in getaran_list_kritis:

    status = cetak_hasil(
        arus_kritis,
        suhu_kritis,
        RPM_KONTROL,
        getaran
    )

    hasil_getaran_kritis.append(
        (getaran, status)
    )

perubahan_getaran_kritis = analisis_perubahan(
    "GETARAN",
    hasil_getaran_kritis
)


# ============================================================
# 4. ARUS PADA KONDISI KRITIS
# ============================================================

print("\n")
print("=" * 75)
print("4. ARUS PADA KONDISI KRITIS")
print("=" * 75)

print("""
Kondisi tetap:
Suhu    = 42.0 °C
RPM     = 45 RPM
Getaran = 5.5

Yang diubah:
ARUS
""")

suhu_kritis = 42.0
getaran_kritis = 5.5

print("-" * 75)
print("  ARUS  |  SUHU  |   RPM  | GETARAN | STATUS")
print("-" * 75)

hasil_arus_kritis = []

for arus in arus_list:

    status = cetak_hasil(
        arus,
        suhu_kritis,
        RPM_KONTROL,
        getaran_kritis
    )

    hasil_arus_kritis.append(
        (arus, status)
    )

perubahan_arus_kritis = analisis_perubahan(
    "ARUS",
    hasil_arus_kritis
)


# ============================================================
# RINGKASAN HASIL
# ============================================================

print("\n")
print("=" * 75)
print("                 RINGKASAN HASIL TAHAP 2")
print("=" * 75)


def tampilkan_ringkasan(
    nama,
    kondisi,
    perubahan
):

    print(f"\n{nama}")
    print(f"Kondisi : {kondisi}")

    if not perubahan:

        print("Hasil   : Tidak mengubah status dalam rentang pengujian.")

    else:

        for (
            nilai_sebelum,
            nilai_sesudah,
            status_sebelum,
            status_sesudah
        ) in perubahan:

            print(
                f"Hasil   : {nilai_sebelum} -> {nilai_sesudah} "
                f"({status_sebelum} -> {status_sesudah})"
            )


tampilkan_ringkasan(
    "A. GETARAN - WARNING",
    "Arus 0.40 A | Suhu 37.5 °C | RPM 45",
    perubahan_getaran_warning
)

tampilkan_ringkasan(
    "B. ARUS - WARNING",
    "Suhu 37.5 °C | RPM 45 | Getaran 9.0",
    perubahan_arus_warning
)

tampilkan_ringkasan(
    "C. GETARAN - KRITIS",
    "Arus 0.40 A | Suhu 42 °C | RPM 45",
    perubahan_getaran_kritis
)

tampilkan_ringkasan(
    "D. ARUS - KRITIS",
    "Suhu 42 °C | RPM 45 | Getaran 5.5",
    perubahan_arus_kritis
)


# ============================================================
# KESIMPULAN OTOMATIS
# ============================================================

print("\n")
print("=" * 75)
print("KESIMPULAN SEMENTARA")
print("=" * 75)

print("""
Pengujian tahap 2 digunakan untuk mengetahui apakah
ARUS dan GETARAN dapat mengubah keputusan model ketika
sistem sudah berada pada kondisi WARNING atau KRITIS.

Interpretasi:

- Jika perubahan GETARAN menyebabkan perpindahan status,
  maka GETARAN memiliki pengaruh terhadap keputusan model
  pada kondisi tersebut.

- Jika perubahan ARUS menyebabkan perpindahan status,
  maka ARUS memiliki pengaruh terhadap keputusan model
  pada kondisi tersebut.

- Jika tidak ada perubahan status, bukan berarti variabel
  tersebut tidak digunakan model. Artinya, pada kondisi
  pengujian tersebut perubahan satu variabel saja belum
  cukup untuk mengubah keputusan model.

- RPM tetap diperlakukan sebagai fitur pendukung dan
  TIDAK digunakan sebagai threshold utama karena sensor
  optocoupler memiliki pembacaan yang tidak stabil.

Setelah tahap 2 selesai, hasil ini dapat digunakan untuk
membangun fitur penjelasan:

    "Mengapa MANDOR AI memberikan NORMAL/WARNING/KRITIS?"

tanpa mengubah model AI yang sudah ada.
""")

print("=" * 75)
print("UJI SENSITIVITAS TAHAP 2 SELESAI")
print("=" * 75)

