from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import json
import csv
import os
from datetime import datetime
import paho.mqtt.client as mqtt

# Pengaturan Broker MQTT (Sesuaikan dengan yang ada di ESP32)
BROKER = "broker.emqx.io"
PORT = 1883
TOPIC = "mesin/monitoring/data"

CSV_FILE = str(ROOT / "data/sensor/dataset_konveyor.csv")

# Inisialisasi file CSV dan buat header jika belum ada
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "status", "arus", "suhu_objek", "suhu_area", "kecepatan", "getaran", "label"])
    print(f"File {CSV_FILE} berhasil dibuat.")

def on_connect(client, userdata, flags, rc):
    print(f"Terhubung ke MQTT Broker dengan kode: {rc}")
    client.subscribe(TOPIC)

def on_message(client, userdata, msg):
    try:
        payload = msg.payload.decode('utf-8')
        data = json.loads(payload)
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        status = data.get("status", "MAJU")
        arus = data.get("arus", 0.0)
        suhu_objek = data.get("suhu_objek", 0.0)
        suhu_area = data.get("suhu_area", 0.0)
        kecepatan = data.get("kecepatan", 0.0)
        getaran = data.get("getaran", 0)
        
        # Tentukan label sementara (0 = Normal, 1 = Anomali/Kritis)
        # Anda bisa mengubah label ini secara manual saat melakukan skenario pengujian
        label = 0 

        # Simpan baris data ke CSV
        with open(CSV_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, status, arus, suhu_objek, suhu_area, kecepatan, getaran, label])
            
        print(f"[{timestamp}] Data tersimpan -> Arus: {arus}A | Suhu: {suhu_objek}°C | Getaran: {getaran} | Kecepatan: {kecepatan}")
        
    except Exception as e:
        print(f"Gagal memparsing data: {e}")

# Konfigurasi Client MQTT
client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message

print(f"Menghubungkan ke broker {BROKER}:{PORT}...")
client.connect(BROKER, PORT, 60)

# Jalankan program terus-menerus untuk merekam data
client.loop_forever()