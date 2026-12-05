# ==========================================================
# MAESTRO AI V3.3 - FINAL
# AI MOTOR MONITOR & CONTROLLER
# Google Coral USB Accelerator + MQTT + ESP32
# ==========================================================

import argparse
import os
import time
import json
import pickle
import numpy as np
import paho.mqtt.client as mqtt

# ==========================================================
# KONFIGURASI
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "sensor",
    "model_mandor_quant_edgetpu.tflite"
)

FALLBACK_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "sensor",
    "model_mandor_quant.tflite"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "sensor",
    "scaler_coral.pkl"
)

# Google Coral Edge TPU DLL
CORAL_DLL = r"C:\Windows\System32\edgetpu.dll"

# MQTT
MQTT_BROKER = "broker.emqx.io"
MQTT_PORT = 1883

TOPIC_SENSOR = "mesin/monitoring/data"
TOPIC_CONTROL = "mesin/kontrol/perintah"

MQTT_CLIENT_ID = "MAESTRO_AI_V3_3"

# ==========================================================
# PWM MOTOR
# ==========================================================

PWM_NORMAL = 255
PWM_WARNING = 220
PWM_KRITIS = 0

# ==========================================================
# STABILIZER
# ==========================================================

STABLE_COUNT_REQUIRED = 3

# KRITIS langsung dikirim tanpa menunggu stabilizer
KRITIS_IMMEDIATE = True

# Minimal interval perubahan command
MIN_CHANGE_INTERVAL = 2.0

# Interval explainability
EXPLANATION_INTERVAL = 10.0

# ==========================================================
# CLASS AI
# ==========================================================

CLASS_NAMES = {
    0: "NORMAL",
    1: "WARNING",
    2: "KRITIS"
}

# ==========================================================
# FITUR
# ==========================================================

FEATURES = [
    "arus",
    "suhu",
    "rpm",
    "getaran"
]

# ==========================================================
# GLOBAL
# ==========================================================

interpreter = None
input_details = None
output_details = None

input_scale = None
input_zero_point = None

output_scale = None
output_zero_point = None

scaler = None
mqtt_client = None

stable_status = None
stable_pwm = 0

candidate_status = None
candidate_count = 0

last_command_time = 0
last_explanation_time = 0

last_sensor_data = None


# ==========================================================
# LOAD CORAL
# ==========================================================

def load_model(force_cpu=False):

    global interpreter
    global input_details
    global output_details

    global input_scale
    global input_zero_point

    global output_scale
    global output_zero_point

    print()
    print("=" * 65)
    print("MEMUAT MODEL GOOGLE CORAL EDGE TPU")
    print("=" * 65)

    # ------------------------------------------------------
    # Import TensorFlow Lite Runtime
    # ------------------------------------------------------

    try:

        from tflite_runtime.interpreter import Interpreter
        from tflite_runtime.interpreter import load_delegate

    except ImportError:

        try:

            import tensorflow as tf

            Interpreter = tf.lite.Interpreter
            load_delegate = tf.lite.experimental.load_delegate

            print("[OK] Menggunakan TensorFlow Lite runtime")

        except Exception as e:

            print("[ERROR] Runtime TFLite tidak tersedia")
            print(e)

            raise

    # ------------------------------------------------------
    # Load model CPU fallback
    # ------------------------------------------------------

    if not os.path.exists(MODEL_PATH):

        print("[ERROR] Model Edge TPU tidak ditemukan:")
        print(MODEL_PATH)

        raise FileNotFoundError(MODEL_PATH)

    # ------------------------------------------------------
    # Load edgetpu.dll and create delegate
    # ------------------------------------------------------

    if force_cpu:

        print(
            "[INFO] Mode CPU-only aktif; Edge TPU delegate dilewati."
        )

    elif os.path.exists(CORAL_DLL):

        print("[OK] edgetpu.dll ditemukan")

        try:

            edgetpu_delegate = load_delegate(
                CORAL_DLL,
                {"device": "usb"}
            )

            print("[OK] Edge TPU delegate berhasil dimuat")

            interpreter = Interpreter(
                model_path=MODEL_PATH,
                experimental_delegates=[edgetpu_delegate]
            )

            interpreter.allocate_tensors()

            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()

            input_quant = input_details[0]["quantization"]
            input_scale = input_quant[0]
            input_zero_point = input_quant[1]

            output_quant = output_details[0]["quantization"]
            output_scale = output_quant[0]
            output_zero_point = output_quant[1]

            print()
            print("MODEL INFORMATION")
            print("-" * 65)

            print("Input shape       :", input_details[0]["shape"])
            print("Input dtype       :", input_details[0]["dtype"])

            print(
                "Input quant       :",
                input_scale,
                input_zero_point
            )

            print("Output shape      :", output_details[0]["shape"])
            print("Output dtype      :", output_details[0]["dtype"])

            print(
                "Output quant      :",
                output_scale,
                output_zero_point
            )

            print()
            print("[OK] MODEL CORAL SIAP")
            print("=" * 65)

            return

        except Exception as e:

            print("[WARNING] Edge TPU delegate gagal:", e)
            print("[WARNING] Beralih ke fallback CPU model.")

    else:

        print("[WARNING] edgetpu.dll tidak ditemukan:")
        print(CORAL_DLL)
        print("[WARNING] Beralih ke fallback CPU model.")

    # ------------------------------------------------------
    # Fallback CPU model
    # ------------------------------------------------------

    if not os.path.exists(FALLBACK_MODEL_PATH):

        print("[ERROR] Model CPU fallback tidak ditemukan:")
        print(FALLBACK_MODEL_PATH)

        raise FileNotFoundError(FALLBACK_MODEL_PATH)

    print("[OK] Model CPU fallback ditemukan:")
    print(FALLBACK_MODEL_PATH)

    interpreter = Interpreter(
        model_path=FALLBACK_MODEL_PATH
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_quant = input_details[0]["quantization"]
    input_scale = input_quant[0]
    input_zero_point = input_quant[1]

    output_quant = output_details[0]["quantization"]
    output_scale = output_quant[0]
    output_zero_point = output_quant[1]

    print()
    print("MODEL INFORMATION")
    print("-" * 65)

    print("Input shape       :", input_details[0]["shape"])
    print("Input dtype       :", input_details[0]["dtype"])

    print(
        "Input quant       :",
        input_scale,
        input_zero_point
    )

    print("Output shape      :", output_details[0]["shape"])
    print("Output dtype      :", output_details[0]["dtype"])

    print(
        "Output quant      :",
        output_scale,
        output_zero_point
    )

    print()
    print("[OK] MODEL CPU FALLBACK SIAP")
    print("=" * 65)


# ==========================================================
# LOAD SCALER
# ==========================================================

def load_scaler():

    global scaler

    print()
    print("MEMUAT SCALER...")

    if not os.path.exists(SCALER_PATH):

        print("[ERROR] scaler_coral.pkl tidak ditemukan:")
        print(SCALER_PATH)

        raise FileNotFoundError(SCALER_PATH)

    with open(
        SCALER_PATH,
        "rb"
    ) as f:

        scaler = pickle.load(f)

    print("[OK] scaler_coral.pkl berhasil dimuat")


# ==========================================================
# PREDIKSI AI
# ==========================================================

def prediksi_ai(
    arus,
    suhu,
    rpm,
    getaran,
    verbose=False
):

    # ------------------------------------------------------
    # Buat input sesuai urutan training
    # ------------------------------------------------------

    X = np.array(
        [[
            arus,
            suhu,
            rpm,
            getaran
        ]],
        dtype=np.float32
    )

    # ------------------------------------------------------
    # Scaling
    # ------------------------------------------------------

    X_scaled = scaler.transform(X)

    # ------------------------------------------------------
    # Quantization INT8
    # ------------------------------------------------------

    X_quant = (
        X_scaled / input_scale
        + input_zero_point
    )

    X_quant = np.round(
        X_quant
    ).astype(
        np.int8
    )

    # ------------------------------------------------------
    # Set input
    # ------------------------------------------------------

    interpreter.set_tensor(
        input_details[0]["index"],
        X_quant
    )

    # ------------------------------------------------------
    # Jalankan Coral
    # ------------------------------------------------------

    interpreter.invoke()

    # ------------------------------------------------------
    # Ambil output
    # ------------------------------------------------------

    output_quant = interpreter.get_tensor(
        output_details[0]["index"]
    )

    # ------------------------------------------------------
    # Dequantization
    # ------------------------------------------------------

    output_float = (
        output_quant.astype(np.float32)
        - output_zero_point
    ) * output_scale

    scores = output_float[0]

    # ------------------------------------------------------
    # Normalisasi
    # ------------------------------------------------------

    scores = np.maximum(
        scores,
        0
    )

    total = np.sum(scores)

    if total > 0:

        probabilities = (
            scores / total
        )

    else:

        probabilities = np.array(
            [0.0, 0.0, 0.0]
        )

    predicted_class = int(
        np.argmax(probabilities)
    )

    status = CLASS_NAMES[
        predicted_class
    ]

    confidence = float(
        probabilities[predicted_class]
        * 100
    )

    if verbose:

        print()
        print("AI PREDICTION")
        print("-" * 65)

        print(
            f"Arus     : {arus:.3f} A"
        )

        print(
            f"Suhu     : {suhu:.2f} °C"
        )

        print(
            f"RPM      : {rpm:.2f}"
        )

        print(
            f"Getaran  : {getaran:.3f}"
        )

        print()

        print(
            f"NORMAL   : {probabilities[0] * 100:.2f}%"
        )

        print(
            f"WARNING  : {probabilities[1] * 100:.2f}%"
        )

        print(
            f"KRITIS   : {probabilities[2] * 100:.2f}%"
        )

        print()

        print(
            f"HASIL    : {status}"
        )

        print(
            f"CONF     : {confidence:.2f}%"
        )

    return status, confidence, probabilities


# ==========================================================
# PWM SESUAI STATUS
# ==========================================================

def get_pwm(status):

    if status == "NORMAL":

        return PWM_NORMAL

    elif status == "WARNING":

        return PWM_WARNING

    elif status == "KRITIS":

        return PWM_KRITIS

    return 0


# ==========================================================
# KIRIM COMMAND MOTOR
# ==========================================================

def kirim_perintah_motor(
    status,
    pwm,
    force=False
):

    global stable_status
    global stable_pwm
    global last_command_time

    now = time.time()

    # ------------------------------------------------------
    # Cegah command yang sama dikirim berulang
    # ------------------------------------------------------

    if not force:

        if (
            status == stable_status
            and pwm == stable_pwm
        ):

            return False

    # ------------------------------------------------------
    # Cooldown
    # ------------------------------------------------------

    elapsed = (
        now - last_command_time
    )

    if (
        elapsed < MIN_CHANGE_INTERVAL
        and status != "KRITIS"
        and not force
    ):

        return False

    # ------------------------------------------------------
    # Payload
    # ------------------------------------------------------

    payload = {
        "status": status,
        "pwm": pwm
    }

    try:

        result = mqtt_client.publish(
            TOPIC_CONTROL,
            json.dumps(payload),
            qos=0,
            retain=False
        )

        if result.rc == mqtt.MQTT_ERR_SUCCESS:

            print()
            print(">>> COMMAND MOTOR")
            print(
                f"    STATUS : {status}"
            )
            print(
                f"    PWM    : {pwm}"
            )

            stable_status = status
            stable_pwm = pwm

            last_command_time = now

            return True

        else:

            print(
                "[ERROR] MQTT publish gagal:",
                result.rc
            )

    except Exception as e:

        print(
            "[ERROR] Kirim command:",
            e
        )

    return False


# ==========================================================
# STABILIZER STATUS
# ==========================================================

def proses_status(
    predicted_status
):

    global candidate_status
    global candidate_count

    # ------------------------------------------------------
    # KRITIS IMMEDIATE
    # ------------------------------------------------------

    if (
        predicted_status == "KRITIS"
        and KRITIS_IMMEDIATE
    ):

        candidate_status = None
        candidate_count = 0

        if stable_status != "KRITIS":
            pwm = get_pwm(
                "KRITIS"
            )

            kirim_perintah_motor(
                "KRITIS",
                pwm,
                force=True
            )

        return

    # ------------------------------------------------------
    # Jika sama dengan status stabil
    # ------------------------------------------------------

    if predicted_status == stable_status:

        candidate_status = None
        candidate_count = 0

        return

    # ------------------------------------------------------
    # Kandidat baru
    # ------------------------------------------------------

    if predicted_status != candidate_status:

        candidate_status = predicted_status
        candidate_count = 1

        print()
        print(
            f"[STABILIZER] Kandidat: "
            f"{predicted_status}"
        )

        print(
            f"[STABILIZER] "
            f"1/{STABLE_COUNT_REQUIRED}"
        )

        return

    # ------------------------------------------------------
    # Kandidat sama
    # ------------------------------------------------------

    candidate_count += 1

    print(
        f"[STABILIZER] "
        f"{predicted_status}: "
        f"{candidate_count}/"
        f"{STABLE_COUNT_REQUIRED}"
    )

    # ------------------------------------------------------
    # Status sudah stabil
    # ------------------------------------------------------

    if (
        candidate_count
        >= STABLE_COUNT_REQUIRED
    ):

        pwm = get_pwm(
            predicted_status
        )

        print()
        print(
            "[STABILIZER] STATUS STABIL"
        )

        kirim_perintah_motor(
            predicted_status,
            pwm
        )

        candidate_status = None
        candidate_count = 0


# ==========================================================
# EXPLAINABILITY
# ==========================================================

def jalankan_explainability(
    arus,
    suhu,
    rpm,
    getaran
):

    global last_explanation_time

    now = time.time()

    if (
        now - last_explanation_time
        < EXPLANATION_INTERVAL
    ):

        return

    last_explanation_time = now

    try:

        base_status, base_conf, _ = prediksi_ai(
            arus,
            suhu,
            rpm,
            getaran
        )

        print()
        print("=" * 65)
        print("AI EXPLAINABILITY / LOCAL SENSITIVITY")
        print("=" * 65)

        print(
            f"Status dasar : {base_status}"
        )

        print(
            f"Confidence   : {base_conf:.2f}%"
        )

        # --------------------------------------------------
        # Arus
        # --------------------------------------------------

        print()
        print("1. PENGARUH ARUS")

        for delta in [
            -0.20,
            -0.10,
            -0.05,
             0.05,
             0.10,
             0.20
        ]:

            value = max(
                0,
                arus + delta
            )

            status, _, _ = prediksi_ai(
                value,
                suhu,
                rpm,
                getaran
            )

            print(
                f"  Arus {value:.3f} A "
                f"-> {status}"
            )

        # --------------------------------------------------
        # Suhu
        # --------------------------------------------------

        print()
        print("2. PENGARUH SUHU")

        for delta in [
            -3,
            -2,
            -1,
             1,
             2,
             3
        ]:

            value = suhu + delta

            status, _, _ = prediksi_ai(
                arus,
                value,
                rpm,
                getaran
            )

            print(
                f"  Suhu {value:.2f} °C "
                f"-> {status}"
            )

        # --------------------------------------------------
        # RPM
        # --------------------------------------------------

        print()
        print("3. PENGARUH RPM")

        for delta in [
            -60,
            -30,
            -10,
             10,
             30,
             60
        ]:

            value = max(
                0,
                rpm + delta
            )

            status, _, _ = prediksi_ai(
                arus,
                suhu,
                value,
                getaran
            )

            print(
                f"  RPM {value:.2f} "
                f"-> {status}"
            )

        # --------------------------------------------------
        # Getaran
        # --------------------------------------------------

        print()
        print("4. PENGARUH GETARAN")

        for delta in [
            -1.5,
            -1.0,
            -0.5,
             0.5,
             1.0,
             1.5
        ]:

            value = max(
                0,
                getaran + delta
            )

            status, _, _ = prediksi_ai(
                arus,
                suhu,
                rpm,
                value
            )

            print(
                f"  Getaran {value:.3f} "
                f"-> {status}"
            )

        print("=" * 65)

    except Exception as e:

        print(
            "[WARNING] Explainability gagal:",
            e
        )


# ==========================================================
# MQTT CALLBACK
# ==========================================================

def on_connect(
    client,
    userdata,
    flags,
    reason_code,
    properties=None
):

    if reason_code == 0:

        print()
        print(
            "[MQTT] Terhubung ke broker"
        )

        print(
            "[MQTT] Broker:",
            MQTT_BROKER
        )

        print(
            "[MQTT] Subscribe:",
            TOPIC_SENSOR
        )

        client.subscribe(
            TOPIC_SENSOR,
            qos=0
        )

    else:

        print(
            "[MQTT] Gagal koneksi. Code:",
            reason_code
        )


# ==========================================================
# MQTT DISCONNECT
# ==========================================================

def on_disconnect(
    client,
    userdata,
    disconnect_flags,
    reason_code,
    properties=None
):

    print(
        "[MQTT] Terputus. Code:",
        reason_code
    )


# ==========================================================
# MQTT MESSAGE
# ==========================================================

def on_message(
    client,
    userdata,
    msg
):

    global last_sensor_data

    try:

        payload = msg.payload.decode(
            "utf-8"
        )

        data = json.loads(
            payload
        )

    except Exception as e:

        print(
            "[MQTT] Payload tidak valid:",
            e
        )

        return

    # ------------------------------------------------------
    # Validasi field
    # ------------------------------------------------------

    required_fields = [
        "arus",
        "suhu_objek",
        "kecepatan",
        "getaran"
    ]

    for field in required_fields:

        if field not in data:

            print(
                f"[MQTT] Field '{field}' tidak ada"
            )

            return

    try:

        arus = float(
            data["arus"]
        )

        suhu = float(
            data["suhu_objek"]
        )

        rpm = float(
            data["kecepatan"]
        )

        getaran = float(
            data["getaran"]
        )

    except Exception as e:

        print(
            "[MQTT] Data sensor tidak valid:",
            e
        )

        return

    # ------------------------------------------------------
    # Simpan data
    # ------------------------------------------------------

    last_sensor_data = {
        "arus": arus,
        "suhu": suhu,
        "rpm": rpm,
        "getaran": getaran
    }

    # ------------------------------------------------------
    # Prediksi
    # ------------------------------------------------------

    try:

        status, confidence, probabilities = prediksi_ai(
            arus,
            suhu,
            rpm,
            getaran
        )

    except Exception as e:

        print(
            "[AI ERROR]",
            e
        )

        return

    # ------------------------------------------------------
    # Tampilan monitoring
    # ------------------------------------------------------

    print()
    print("-" * 65)

    print(
        f"Sensor | "
        f"Arus={arus:.3f}A | "
        f"Suhu={suhu:.2f}C | "
        f"RPM={rpm:.2f} | "
        f"Getaran={getaran:.3f}"
    )

    print(
        f"AI     | "
        f"{status} | "
        f"Confidence={confidence:.2f}%"
    )

    print("-" * 65)

    # ------------------------------------------------------
    # Stabilizer
    # ------------------------------------------------------

    proses_status(
        status
    )

    # ------------------------------------------------------
    # Explainability
    # ------------------------------------------------------

    jalankan_explainability(
        arus,
        suhu,
        rpm,
        getaran
    )


# ==========================================================
# SETUP MQTT
# ==========================================================

def setup_mqtt():

    global mqtt_client

    print()
    print("=" * 65)
    print("MENGHUBUNGKAN MQTT")
    print("=" * 65)

    mqtt_client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=MQTT_CLIENT_ID
    )

    mqtt_client.on_connect = on_connect
    mqtt_client.on_message = on_message
    mqtt_client.on_disconnect = on_disconnect

    mqtt_client.connect(
        MQTT_BROKER,
        MQTT_PORT,
        keepalive=60
    )

    mqtt_client.loop_start()

    print(
        "[OK] MQTT client berjalan"
    )


# ==========================================================
# MAIN
# ==========================================================

def main():

    global stable_status
    global stable_pwm

    global candidate_status
    global candidate_count

    parser = argparse.ArgumentParser(
        description="MAESTRO AI motor monitor and MQTT controller."
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Skip Edge TPU delegate initialization and use the CPU TFLite model.",
    )
    args = parser.parse_args()

    # ------------------------------------------------------
    # RESET STATE
    # ------------------------------------------------------

    stable_status = None
    stable_pwm = 0

    candidate_status = None
    candidate_count = 0

    print()
    print("#" * 65)
    print("#              MAESTRO AI V3.3")
    print("#        CORAL + MQTT + ESP32 MOTOR")
    print("#" * 65)

    print()
    print("KONFIGURASI MOTOR")
    print(
        f"  NORMAL  = PWM {PWM_NORMAL}"
    )
    print(
        f"  WARNING = PWM {PWM_WARNING}"
    )
    print(
        f"  KRITIS  = PWM {PWM_KRITIS}"
    )

    print()
    print("AI FEATURES")

    for i, feature in enumerate(
        FEATURES,
        start=1
    ):

        print(
            f"  {i}. {feature}"
        )

    # ------------------------------------------------------
    # Load model
    # ------------------------------------------------------

    load_model(force_cpu=args.cpu_only)

    # ------------------------------------------------------
    # Load scaler
    # ------------------------------------------------------

    load_scaler()

    # ------------------------------------------------------
    # MQTT
    # ------------------------------------------------------

    setup_mqtt()

    print()
    print("=" * 65)
    print("MAESTRO AI SIAP")
    print("=" * 65)

    print()
    print(
        "Menunggu data sensor dari ESP32..."
    )

    print(
        "Tekan CTRL+C untuk menghentikan program."
    )

    # ------------------------------------------------------
    # Loop utama
    # ------------------------------------------------------

    try:

        while True:

            time.sleep(1)

    except KeyboardInterrupt:

        print()
        print()
        print("=" * 65)
        print("CTRL+C TERDETEKSI")
        print("=" * 65)

        print(
            "Mengirim perintah KRITIS..."
        )

        try:

            kirim_perintah_motor(
                "KRITIS",
                0,
                force=True
            )

        except Exception as e:

            print(
                "[WARNING] Gagal kirim KRITIS:",
                e
            )

        time.sleep(1)

        try:

            mqtt_client.loop_stop()
            mqtt_client.disconnect()

        except Exception:
            pass

        print(
            "MAESTRO AI dihentikan."
        )


# ==========================================================
# PROGRAM START
# ==========================================================

if __name__ == "__main__":

    main()