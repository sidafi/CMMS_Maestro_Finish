import json
import pickle
import numpy as np
import paho.mqtt.client as mqtt
import tflite_runtime.interpreter as tflite
from datetime import datetime


# ============================================================
# MANDOR AI - EXPLAINABLE V2
# ============================================================

MQTT_BROKER = "broker.emqx.io"
MQTT_PORT = 1883

TOPIC_SENSOR = "mesin/monitoring/data"
TOPIC_CONTROL = "mesin/kontrol/perintah"

MODEL_PATH = "model_mandor_quant_edgetpu.tflite"
SCALER_PATH = "scaler_coral.pkl"


# ============================================================
# KELAS MODEL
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
# FITUR MODEL
#
# URUTAN HARUS SAMA DENGAN SAAT TRAINING:
#
# [arus, suhu, rpm, getaran]
# ============================================================

FEATURE_NAMES = [
    "arus",
    "suhu",
    "rpm",
    "getaran"
]


# ============================================================
# STEP ANALISIS
#
# Ini BUKAN threshold keputusan motor.
# Hanya digunakan untuk melihat sensitivitas model.
#
# Setiap variabel akan diuji beberapa tingkat naik/turun.
# ============================================================

EXPLANATION_STEPS = {

    "arus": [
        -0.20,
        -0.10,
        -0.05,
         0.05,
         0.10,
         0.20
    ],

    "suhu": [
        -3.0,
        -2.0,
        -1.0,
         1.0,
         2.0,
         3.0
    ],

    "rpm": [
        -60.0,
        -30.0,
        -10.0,
         10.0,
         30.0,
         60.0
    ],

    "getaran": [
        -1.5,
        -1.0,
        -0.5,
         0.5,
         1.0,
         1.5
    ]
}


# ============================================================
# LOAD SCALER
# ============================================================

print("=" * 70)
print("        MANDOR AI - EXPLAINABLE V2")
print("        GOOGLE CORAL EDGE TPU")
print("=" * 70)

print("\n[1] Memuat scaler...")

with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

print("    Scaler berhasil dimuat.")


# ============================================================
# LOAD CORAL MODEL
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
# PREPROCESSING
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
# PREDIKSI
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
# ANALISIS MULTI-LEVEL
# ============================================================

def explain_prediction(data):

    # --------------------------------------------------------
    # Prediksi baseline
    # --------------------------------------------------------

    baseline_class, baseline_output = predict(data)

    baseline_status = CLASS_NAMES[
        baseline_class
    ]

    explanation = {}

    # --------------------------------------------------------
    # Analisis setiap fitur
    # --------------------------------------------------------

    for feature in FEATURE_NAMES:

        nilai_asli = data[feature]

        steps = EXPLANATION_STEPS[
            feature
        ]

        hasil_perubahan = []

        tetap = 0
        berubah = 0

        perubahan_menjauh = 0
        perubahan_mendekat = 0

        for step in steps:

            data_test = data.copy()

            nilai_baru = nilai_asli + step

            # Jangan biarkan nilai fisik negatif
            if feature in ["arus", "rpm", "getaran"]:

                nilai_baru = max(
                    0,
                    nilai_baru
                )

            data_test[feature] = nilai_baru

            class_test, _ = predict(
                data_test
            )

            status_test = CLASS_NAMES[
                class_test
            ]

            if class_test == baseline_class:

                tetap += 1

            else:

                berubah += 1

                # --------------------------------------------
                # Arah perubahan terhadap status baseline
                # --------------------------------------------

                if class_test > baseline_class:

                    perubahan_menjauh += 1

                else:

                    perubahan_mendekat += 1

            hasil_perubahan.append({
                "step": step,
                "nilai": nilai_baru,
                "kelas": class_test,
                "status": status_test
            })

        total_test = len(steps)

        sensitivity_ratio = (
            berubah / total_test
        )

        # ----------------------------------------------------
        # Kategori sensitivitas
        # ----------------------------------------------------

        if sensitivity_ratio >= 0.50:

            kategori = "TINGGI"

        elif sensitivity_ratio >= 0.17:

            kategori = "SEDANG"

        else:

            kategori = "RENDAH"

        explanation[feature] = {

            "nilai": nilai_asli,

            "tetap": tetap,

            "berubah": berubah,

            "total": total_test,

            "ratio": sensitivity_ratio,

            "kategori": kategori,

            "menjauh": perubahan_menjauh,

            "mendekat": perubahan_mendekat,

            "detail": hasil_perubahan
        }

    return (
        baseline_class,
        baseline_status,
        explanation
    )


# ============================================================
# RANKING FAKTOR
# ============================================================

def rank_explanation(explanation):

    ranking = []

    for feature, result in explanation.items():

        # Semakin banyak perubahan status,
        # semakin sensitif terhadap fitur tersebut.
        score = result["berubah"]

        ranking.append(
            (
                feature,
                score
            )
        )

    ranking.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return ranking


# ============================================================
# FORMAT NAMA FITUR
# ============================================================

def nama_fitur(feature):

    nama = {
        "arus": "ARUS",
        "suhu": "SUHU",
        "rpm": "RPM",
        "getaran": "GETARAN"
    }

    return nama.get(
        feature,
        feature.upper()
    )


# ============================================================
# CETAK DETAIL SENSITIVITAS
# ============================================================

def print_sensitivity_detail(
    feature,
    result
):

    print()

    print(
        f"{nama_fitur(feature)}"
    )

    print(
        f"  Nilai saat ini : {result['nilai']:.3f}"
    )

    print(
        f"  Sensitivitas   : {result['kategori']}"
    )

    print(
        f"  Perubahan      : "
        f"{result['berubah']}/{result['total']} percobaan"
    )

    # --------------------------------------------------------
    # Detail perubahan
    # --------------------------------------------------------

    perubahan = [
        item
        for item in result["detail"]
        if item["kelas"] != baseline_class_global
    ]

    if perubahan:

        print(
            "  Perubahan status:"
        )

        for item in perubahan:

            print(
                f"    {item['nilai']:.3f}"
                f" → {item['status']}"
            )

    else:

        print(
            "  Tidak ditemukan perubahan kelas "
            "dalam rentang perturbasi."
        )


# ============================================================
# CETAK HASIL EXPLAINABLE
# ============================================================

def print_explanation(data):

    global baseline_class_global

    (
        baseline_class,
        status,
        explanation
    ) = explain_prediction(data)

    baseline_class_global = baseline_class

    pwm = PWM_STATUS[
        status
    ]

    print()
    print()
    print("=" * 70)

    print(
        f"STATUS AI : {status}"
    )

    print(
        f"PWM       : {pwm}"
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

    print("EXPLAINABLE AI V2")

    print(
        "Analisis dilakukan dengan perturbasi lokal."
    )

    print(
        "Keputusan motor tetap berasal dari model Coral."
    )

    print("-" * 70)

    # --------------------------------------------------------
    # Ranking
    # --------------------------------------------------------

    ranking = rank_explanation(
        explanation
    )

    print(
        "RANKING SENSITIVITAS:"
    )

    nomor = 1

    for feature, score in ranking:

        result = explanation[
            feature
        ]

        print(
            f"{nomor}. "
            f"{nama_fitur(feature):<10}"
            f" → {result['kategori']:<7}"
            f" ({result['berubah']}/{result['total']} berubah)"
        )

        nomor += 1

    print("-" * 70)

    # --------------------------------------------------------
    # Detail semua variabel
    # --------------------------------------------------------

    print(
        "DETAIL ANALISIS:"
    )

    for feature, _ in ranking:

        result = explanation[
            feature
        ]

        print_sensitivity_detail(
            feature,
            result
        )

    # --------------------------------------------------------
    # RPM warning
    # --------------------------------------------------------

    print()
    print(
        "⚠ CATATAN RPM:"
    )

    print(
        "  RPM/kecepatan tetap digunakan sebagai"
    )

    print(
        "  fitur model karena merupakan bagian"
    )

    print(
        "  dari input saat training."
    )

    print(
        "  Namun RPM tidak digunakan sebagai"
    )

    print(
        "  threshold kontrol manual karena"
    )

    print(
        "  sensor optocoupler tidak stabil."
    )

    # --------------------------------------------------------
    # Kesimpulan
    # --------------------------------------------------------

    print()
    print("-" * 70)

    print(
        "KESIMPULAN LOKAL MODEL:"
    )

    faktor_utama = ranking[0][0]

    faktor_result = explanation[
        faktor_utama
    ]

    if faktor_result["berubah"] > 0:

        print(
            f"Faktor paling sensitif pada kondisi"
        )

        print(
            f"saat ini adalah: "
            f"{nama_fitur(faktor_utama)}"
        )

    else:

        print(
            "Tidak ada fitur yang mengubah kelas"
        )

        print(
            "dalam rentang perturbasi yang diuji."
        )

    print(
        "Analisis ini bukan threshold kontrol."
    )

    print(
        "Model Coral tetap menjadi pengambil keputusan."
    )

    # --------------------------------------------------------
    # Tindakan
    # --------------------------------------------------------

    print("-" * 70)

    print(
        "TINDAKAN MOTOR"
    )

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
# KIRIM PERINTAH MOTOR
# ============================================================

def kirim_perintah_motor(
    client,
    status
):

    pwm = PWM_STATUS[
        status
    ]

    command = {

        "status": status,

        "pwm": pwm,

        "source": "MANDOR_AI",

        "explainable": True,

        "explainable_version": "V2",

        "timestamp":
            datetime.now().isoformat()
    }

    payload = json.dumps(
        command
    )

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

def on_connect(
    client,
    userdata,
    flags,
    rc
):

    if rc == 0:

        print()
        print(
            "[MQTT] Terhubung ke broker."
        )

        client.subscribe(
            TOPIC_SENSOR
        )

        print(
            f"[MQTT] Subscribe: "
            f"{TOPIC_SENSOR}"
        )

    else:

        print(
            f"[MQTT] Gagal terhubung."
            f" RC = {rc}"
        )


# ============================================================
# MQTT MESSAGE
# ============================================================

def on_message(
    client,
    userdata,
    msg
):

    try:

        payload = (
            msg.payload.decode()
        )

        data_masuk = json.loads(
            payload
        )

        print()
        print(
            "[MQTT] Data sensor diterima:"
        )

        print(
            payload
        )

        # ----------------------------------------------------
        # FORMAT DATA ESP32
        #
        # ESP32:
        # arus
        # suhu_objek
        # kecepatan
        # getaran
        #
        # Model:
        # arus
        # suhu
        # rpm
        # getaran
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
                    f"[ERROR] Data "
                    f"'{feature}' tidak tersedia."
                )

                return

        # ----------------------------------------------------
        # Mapping ESP32 → MODEL
        # ----------------------------------------------------

        data = {

            "arus":
                float(
                    data_masuk["arus"]
                ),

            "suhu":
                float(
                    data_masuk["suhu_objek"]
                ),

            "rpm":
                float(
                    data_masuk["kecepatan"]
                ),

            "getaran":
                float(
                    data_masuk["getaran"]
                )
        }

        # ----------------------------------------------------
        # Explainable AI
        # ----------------------------------------------------

        print_explanation(
            data
        )

        # ----------------------------------------------------
        # Prediksi utama
        # ----------------------------------------------------

        predicted_class, _ = predict(
            data
        )

        status = CLASS_NAMES[
            predicted_class
        ]

        # ----------------------------------------------------
        # Kontrol motor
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
# CONNECT MQTT
# ============================================================

print()
print(
    "[3] Menghubungkan ke MQTT..."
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

client.connect(
    MQTT_BROKER,
    MQTT_PORT,
    60
)


# ============================================================
# READY
# ============================================================

print()
print("=" * 70)

print(
    "        MANDOR AI SIAP"
)

print(
    "        EXPLAINABLE AI V2 AKTIF"
)

print("=" * 70)
print()


# ============================================================
# LOOP MQTT
# ============================================================

client.loop_forever()