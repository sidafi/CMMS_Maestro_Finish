import json
import pickle
import numpy as np
import paho.mqtt.client as mqtt
import tflite_runtime.interpreter as tflite
from datetime import datetime


# ============================================================
# KONFIGURASI
# ============================================================

MQTT_BROKER = "broker.emqx.io"
MQTT_PORT = 1883

TOPIC_SENSOR = "mesin/monitoring/data"
TOPIC_CONTROL = "mesin/kontrol/perintah"

MODEL_PATH = "model_mandor_quant_edgetpu.tflite"
SCALER_PATH = "scaler_coral.pkl"


# ============================================================
# KONFIGURASI KELAS AI
# ============================================================

CLASS_NAMES = {
    0: "NORMAL",
    1: "WARNING",
    2: "KRITIS"
}

PWM_STATUS = {
    "NORMAL": 255,
    "WARNING": 130,
    "KRITIS": 0
}


# ============================================================
# LANGKAH PERTURBASI
# ============================================================
# Nilai ini digunakan hanya untuk ANALISIS.
# Tidak digunakan sebagai threshold keputusan motor.
#
# Arus     : Ampere
# Suhu     : Celsius
# RPM      : RPM
# Getaran  : nilai RMS
# ============================================================

PERTURBATION_STEPS = {
    "arus": 0.05,
    "suhu": 1.0,
    "rpm": 10.0,
    "getaran": 0.5
}


FEATURE_NAMES = [
    "arus",
    "suhu",
    "rpm",
    "getaran"
]


# ============================================================
# LOAD SCALER
# ============================================================

print("=" * 70)
print("        MANDOR AI - EXPLAINABLE EDGE TPU")
print("=" * 70)

print("\n[1] Memuat scaler...")

with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

print("    Scaler berhasil dimuat.")


# ============================================================
# LOAD MODEL CORAL
# ============================================================

print("\n[2] Memuat model Coral Edge TPU...")

interpreter = tflite.Interpreter(
    model_path=MODEL_PATH,
    experimental_delegates=[
        tflite.load_delegate("edgetpu.dll")
    ]
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_index = input_details[0]["index"]
output_index = output_details[0]["index"]

input_scale, input_zero_point = input_details[0]["quantization"]
output_scale, output_zero_point = output_details[0]["quantization"]

print("    Model berhasil dimuat.")
print("    Input :", input_details[0]["shape"])
print("    Output:", output_details[0]["shape"])
print("    Coral Edge TPU aktif.")


# ============================================================
# FUNGSI PREPROCESSING
# ============================================================

def preprocess(data):

    fitur = np.array([[
        data["arus"],
        data["suhu"],
        data["rpm"],
        data["getaran"]
    ]], dtype=np.float32)

    # StandardScaler
    fitur_scaled = scaler.transform(fitur)

    # Quantization INT8
    fitur_int8 = np.round(
        fitur_scaled / input_scale
        + input_zero_point
    ).astype(np.int8)

    return fitur_int8


# ============================================================
# FUNGSI PREDIKSI CORAL
# ============================================================

def predict(data):

    input_data = preprocess(data)

    interpreter.set_tensor(
        input_index,
        input_data
    )

    interpreter.invoke()

    output_data = interpreter.get_tensor(
        output_index
    )

    # Dequantization
    output_float = (
        output_data.astype(np.float32)
        - output_zero_point
    ) * output_scale

    output_float = output_float[0]

    predicted_class = int(
        np.argmax(output_float)
    )

    return predicted_class, output_float


# ============================================================
# FUNGSI ANALISIS EXPLAINABLE
# ============================================================

def explain_prediction(data):

    # Prediksi awal
    baseline_class, baseline_output = predict(data)

    baseline_status = CLASS_NAMES[baseline_class]

    hasil = {}

    for feature in FEATURE_NAMES:

        step = PERTURBATION_STEPS[feature]

        nilai_asli = data[feature]

        # ----------------------------------------
        # Perturbasi turun
        # ----------------------------------------

        data_down = data.copy()
        data_down[feature] = nilai_asli - step

        class_down, output_down = predict(data_down)

        # ----------------------------------------
        # Perturbasi naik
        # ----------------------------------------

        data_up = data.copy()
        data_up[feature] = nilai_asli + step

        class_up, output_up = predict(data_up)

        # ----------------------------------------
        # Analisis perubahan
        # ----------------------------------------

        perubahan = []

        if class_down != baseline_class:

            perubahan.append(
                f"turun → {CLASS_NAMES[class_down]}"
            )

        if class_up != baseline_class:

            perubahan.append(
                f"naik → {CLASS_NAMES[class_up]}"
            )

        # ----------------------------------------
        # Klasifikasi kontribusi lokal
        # ----------------------------------------

        if len(perubahan) >= 2:

            kategori = "SANGAT SENSITIF"

        elif len(perubahan) == 1:

            kategori = "MENDUKUNG KEPUTUSAN"

        else:

            kategori = "TIDAK MENGUBAH KEPUTUSAN LOKAL"

        hasil[feature] = {
            "nilai": nilai_asli,
            "turun": class_down,
            "naik": class_up,
            "kategori": kategori,
            "perubahan": perubahan
        }

    return baseline_class, baseline_status, hasil


# ============================================================
# FUNGSI MENENTUKAN URUTAN FAKTOR
# ============================================================

def rank_explanation(explanation):

    ranking = []

    for feature, result in explanation.items():

        score = 0

        if result["kategori"] == "SANGAT SENSITIF":
            score = 3

        elif result["kategori"] == "MENDUKUNG KEPUTUSAN":
            score = 2

        elif result["kategori"] == "TIDAK MENGUBAH KEPUTUSAN LOKAL":
            score = 1

        ranking.append(
            (feature, score)
        )

    ranking.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return ranking


# ============================================================
# FUNGSI CETAK HASIL EXPLAINABLE
# ============================================================

def print_explanation(data):

    baseline_class, status, explanation = explain_prediction(data)

    print("\n")
    print("=" * 70)

    print(
        f"STATUS AI : {status}"
    )

    print(
        f"PWM       : {PWM_STATUS[status]}"
    )

    print("-" * 70)

    print("SENSOR")

    print(
        f"Arus      : {data['arus']:.3f} A"
    )

    print(
        f"Suhu      : {data['suhu']:.2f} °C"
    )

    print(
        f"RPM       : {data['rpm']:.2f} RPM"
    )

    print(
        f"Getaran   : {data['getaran']:.3f}"
    )

    print("-" * 70)

    print("ANALISIS EXPLAINABLE AI")

    ranking = rank_explanation(explanation)

    for feature, score in ranking:

        result = explanation[feature]

        nama = feature.upper()

        kategori = result["kategori"]

        if kategori == "SANGAT SENSITIF":

            simbol = "★"

        elif kategori == "MENDUKUNG KEPUTUSAN":

            simbol = "✓"

        else:

            simbol = "~"

        print(
            f"{simbol} {nama:<10}: {kategori}"
        )

        if result["perubahan"]:

            for perubahan in result["perubahan"]:

                print(
                    f"             {perubahan}"
                )

    # --------------------------------------------------------
    # Catatan khusus RPM
    # --------------------------------------------------------

    print()

    print(
        "⚠ RPM       : faktor pendukung saja."
    )

    print(
        "             RPM tidak dijadikan threshold utama"
    )

    print(
        "             karena sensor optocoupler tidak stabil."
    )

    print("-" * 70)

    print("TINDAKAN MOTOR")

    if status == "NORMAL":

        print(
            "Motor berjalan normal → PWM 255"
        )

    elif status == "WARNING":

        print(
            "Motor diperlambat → PWM 130"
        )

    elif status == "KRITIS":

        print(
            "Motor dihentikan → PWM 0"
        )

    print("=" * 70)


# ============================================================
# FUNGSI KIRIM PERINTAH MOTOR
# ============================================================

def kirim_perintah_motor(client, status):

    pwm = PWM_STATUS[status]

    command = {
        "status": status,
        "pwm": pwm,
        "source": "MANDOR_AI",
        "explainable": True,
        "timestamp": datetime.now().isoformat()
    }

    payload = json.dumps(command)

    client.publish(
        TOPIC_CONTROL,
        payload
    )

    print()
    print(
        f"[MQTT] Perintah dikirim → "
        f"{status} | PWM {pwm}"
    )


# ============================================================
# MQTT CONNECT
# ============================================================

def on_connect(client, userdata, flags, rc):

    if rc == 0:

        print()
        print(
            "[MQTT] Terhubung ke broker."
        )

        client.subscribe(
            TOPIC_SENSOR
        )

        print(
            f"[MQTT] Subscribe: {TOPIC_SENSOR}"
        )

    else:

        print(
            f"[MQTT] Gagal terhubung. RC = {rc}"
        )


# ============================================================
# MQTT MESSAGE
# ============================================================

def on_message(client, userdata, msg):

    try:

        payload = msg.payload.decode()

        data_masuk = json.loads(payload)

        print()
        print(
            "[MQTT] Data sensor diterima:"
        )

        print(
            payload
        )

        # ----------------------------------------------------
        # Validasi data
        # ----------------------------------------------------

        required_features = [
            "arus",
            "suhu_objek",
            "kecepatan",
            "getaran"
        ]

        for feature in required_features:

            if feature not in data_masuk:

                print(
                    f"[ERROR] Data '{feature}' tidak tersedia."
                )

                return

        # ----------------------------------------------------
        # Konversi ke float
        # ----------------------------------------------------

        data = {
            "arus": float(data_masuk["arus"]),
            "suhu": float(data_masuk["suhu_objek"]),
            "rpm": float(data_masuk["kecepatan"]),
            "getaran": float(data_masuk["getaran"])
        }

        # ----------------------------------------------------
        # Jalankan Explainable AI
        # ----------------------------------------------------

        print_explanation(
            data
        )

        # ----------------------------------------------------
        # Ambil keputusan utama model
        # ----------------------------------------------------

        predicted_class, _ = predict(
            data
        )

        status = CLASS_NAMES[
            predicted_class
        ]

        # ----------------------------------------------------
        # Kirim perintah motor
        # ----------------------------------------------------

        kirim_perintah_motor(
            client,
            status
        )

    except Exception as e:

        print()
        print(
            "[ERROR] Pemrosesan data gagal:"
        )

        print(
            str(e)
        )


# ============================================================
# MQTT CLIENT
# ============================================================

client = mqtt.Client()

client.on_connect = on_connect
client.on_message = on_message


# ============================================================
# CONNECT BROKER
# ============================================================

print()
print("[3] Menghubungkan ke MQTT...")

client.connect(
    MQTT_BROKER,
    MQTT_PORT,
    60
)

print(
    f"    Broker : {MQTT_BROKER}"
)

print(
    f"    Sensor : {TOPIC_SENSOR}"
)

print(
    f"    Kontrol: {TOPIC_CONTROL}"
)

print()
print("=" * 70)
print("        MANDOR AI SIAP")
print("        EXPLAINABLE MODE AKTIF")
print("=" * 70)
print()


# ============================================================
# LOOP
# ============================================================

client.loop_forever()