import json
import pickle
import numpy as np
import paho.mqtt.client as mqtt

# ==========================================
# 1. PENGATURAN AI & CORAL EDGE TPU
# ==========================================
print("=" * 60)
print("MANDOR AI - CORAL EDGE TPU")
print("=" * 60)

print("Memuat Edge TPU Delegate...")

from tflite_runtime.interpreter import Interpreter, load_delegate

# Load Edge TPU USB Accelerator
delegate = load_delegate(
    r'C:\Windows\System32\edgetpu.dll',
    {'device': 'usb'}
)

print("Edge TPU Delegate berhasil dimuat.")

# ==========================================
# 2. MEMUAT MODEL
# ==========================================
MODEL_PATH = 'model_mandor_quant_edgetpu.tflite'

print(f"Memuat model: {MODEL_PATH}")

interpreter = Interpreter(
    model_path=MODEL_PATH,
    experimental_delegates=[delegate]
)

interpreter.allocate_tensors()

print("Model berhasil dialokasikan ke Edge TPU.")

# ==========================================
# 3. DETAIL INPUT & OUTPUT MODEL
# ==========================================
input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]

input_index = input_details['index']
output_index = output_details['index']

input_scale, input_zero_point = input_details['quantization']

output_scale, output_zero_point = output_details['quantization']

print("\n--- DETAIL MODEL ---")
print("Input shape       :", input_details['shape'])
print("Input dtype       :", input_details['dtype'])
print("Input scale       :", input_scale)
print("Input zero point  :", input_zero_point)

print("Output shape      :", output_details['shape'])
print("Output dtype      :", output_details['dtype'])
print("Output scale      :", output_scale)
print("Output zero point :", output_zero_point)

# ==========================================
# 4. MEMUAT SCALER
# ==========================================
print("\nMemuat scaler.pkl...")

with open('scaler_coral.pkl', 'rb') as f:
    scaler = pickle.load(f)

print("Scaler berhasil dimuat.")

# ==========================================
# 5. PENGATURAN MQTT
# ==========================================
MQTT_BROKER = "broker.emqx.io"
MQTT_PORT = 1883

TOPIC_MONITOR = "mesin/monitoring/data"
TOPIC_KONTROL = "mesin/kontrol/perintah"

# ==========================================
# 6. CALLBACK MQTT - CONNECT
# ==========================================
def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("\n" + "=" * 60)
        print("TERHUBUNG KE MQTT BROKER")
        print("=" * 60)

        print(f"Broker : {MQTT_BROKER}")
        print(f"Port   : {MQTT_PORT}")

        client.subscribe(TOPIC_MONITOR)

        print(f"\nMendengarkan:")
        print(f"  {TOPIC_MONITOR}")

        print(f"\nMengirim perintah:")
        print(f"  {TOPIC_KONTROL}")

        print("\nMenunggu data dari ESP32...\n")

    else:
        print(f"Gagal terhubung ke MQTT. Kode: {rc}")


# ==========================================
# 7. CALLBACK MQTT - MESSAGE
# ==========================================
def on_message(client, userdata, msg):

    try:

        # ------------------------------------------
        # A. BACA DATA MQTT
        # ------------------------------------------
        payload = msg.payload.decode('utf-8')

        print(f"\nData MQTT diterima:")
        print(payload)

        data = json.loads(payload)

        # ------------------------------------------
        # B. AMBIL DATA SENSOR
        # ------------------------------------------
        arus = float(data['arus'])
        suhu = float(data['suhu_objek'])
        rpm = float(data['kecepatan'])
        getaran = float(data['getaran'])

        # ------------------------------------------
        # C. SUSUN INPUT MODEL
        # Urutan HARUS sama dengan saat training
        # ------------------------------------------
        input_mentah = np.array(
            [[arus, suhu, rpm, getaran]],
            dtype=np.float32
        )

        # ------------------------------------------
        # D. SCALING
        # ------------------------------------------
        input_scaled = scaler.transform(input_mentah)

        # ------------------------------------------
        # E. KUANTISASI FLOAT -> INT8
        # ------------------------------------------
        input_quantized = np.round(
            input_scaled / input_scale + input_zero_point
        )

        # Batasi ke range INT8
        input_quantized = np.clip(
            input_quantized,
            -128,
            127
        ).astype(np.int8)

        # ------------------------------------------
        # F. MASUKKAN DATA KE MODEL
        # ------------------------------------------
        interpreter.set_tensor(
            input_index,
            input_quantized
        )

        # ------------------------------------------
        # G. INFERENCE DI CORAL EDGE TPU
        # ------------------------------------------
        interpreter.invoke()

        # ------------------------------------------
        # H. AMBIL OUTPUT MODEL
        # ------------------------------------------
        output_data = interpreter.get_tensor(
            output_index
        )

        # Ambil kelas dengan nilai output terbesar
        kelas_prediksi = int(
            np.argmax(output_data[0])
        )

        # ------------------------------------------
        # I. DEKUANTISASI OUTPUT
        # ------------------------------------------
        output_float = (
            output_data.astype(np.float32)
            - output_zero_point
        ) * output_scale

        # ------------------------------------------
        # J. LOGIKA KEPUTUSAN
        # ------------------------------------------
        if kelas_prediksi == 0:

            status_teks = "NORMAL"

            perintah = {
                "status": status_teks,
                "pwm": 255
            }

        elif kelas_prediksi == 1:

            status_teks = "WARNING"

            perintah = {
                "status": status_teks,
                "pwm": 130
            }

        elif kelas_prediksi == 2:

            status_teks = "KRITIS"

            perintah = {
                "status": status_teks,
                "pwm": 0
            }

        else:

            status_teks = "UNKNOWN"

            perintah = {
                "status": status_teks,
                "pwm": 0
            }

        # ------------------------------------------
        # K. TAMPILKAN HASIL AI
        # ------------------------------------------
        print("\n" + "-" * 60)

        print("HASIL AI MANDOR")
        print("-" * 60)

        print(f"Arus      : {arus} A")
        print(f"Suhu      : {suhu} °C")
        print(f"RPM       : {rpm}")
        print(f"Getaran   : {getaran}")

        print(f"\nKelas     : {kelas_prediksi}")
        print(f"Status    : {status_teks}")

        print(f"Output INT8   : {output_data[0]}")
        print(f"Output FLOAT  : {output_float[0]}")

        print(f"\nPWM       : {perintah['pwm']}")

        print("-" * 60)

        # ------------------------------------------
        # L. KIRIM PERINTAH KE ESP32
        # ------------------------------------------
        hasil_json = json.dumps(perintah)

        client.publish(
            TOPIC_KONTROL,
            hasil_json
        )

        print(
            f"Perintah dikirim ke ESP32: {hasil_json}"
        )

    except KeyError as e:

        print(
            f"ERROR: Data MQTT tidak memiliki field: {e}"
        )

    except json.JSONDecodeError as e:

        print(
            f"ERROR: Payload MQTT bukan JSON valid: {e}"
        )

    except Exception as e:

        print(
            f"ERROR memproses data: {e}"
        )


# ==========================================
# 8. MENJALANKAN MQTT CLIENT
# ==========================================

print("\nMencoba menyambungkan ke MQTT Broker...")

client = mqtt.Client()

client.on_connect = on_connect
client.on_message = on_message

client.connect(
    MQTT_BROKER,
    MQTT_PORT,
    60
)

# ==========================================
# 9. LOOP MQTT
# ==========================================
try:

    client.loop_forever()

except KeyboardInterrupt:

    print("\nProgram dihentikan oleh user.")

finally:

    client.disconnect()

    print("Koneksi MQTT ditutup.")