from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import tensorflow as tf
import pandas as pd
import numpy as np
import pickle

# ==========================================
# 1. MUAT MODEL & SCALER
# ==========================================
print("Memuat model_mandor.h5 dan scaler.pkl...")
model = tf.keras.models.load_model(str(ROOT / "models/sensor/model_mandor.h5"))

with open(str(ROOT / "models/sensor/scaler.pkl"), 'rb') as f:
    scaler = pickle.load(f)

# ==========================================
# 2. FUNGSI GENERATOR DATA REPRESENTATIF
# ==========================================
# Google Coral butuh sedikit data asli untuk mengkalibrasi pembulatan ke INT8
def representative_data_gen():
    # Muat sedikit data dari ketiga file (ambil 50 baris saja dari masing-masing)
    df1 = pd.read_csv(str(ROOT / "data/sensor/Data_Normal.csv"), header=None).iloc[:50, [2, 3, 5, 6]]
    df2 = pd.read_csv(str(ROOT / "data/sensor/Data_Warning.csv"), header=None).iloc[:50, [2, 3, 5, 6]]
    df3 = pd.read_csv(str(ROOT / "data/sensor/Data_Kritis.csv"), header=None).iloc[:50, [2, 3, 5, 6]]
    
    # Gabungkan, paksa jadi angka, dan bersihkan dari NaN
    df_sampel = pd.concat([df1, df2, df3], ignore_index=True)
    for col in df_sampel.columns:
        df_sampel[col] = pd.to_numeric(df_sampel[col], errors='coerce')
    df_sampel = df_sampel.dropna().values
    
    # Skalakan data menggunakan scaler yang sama dengan saat pelatihan
    sampel_scaled = scaler.transform(df_sampel)
    
    # Tembakkan data satu per satu ke dalam converter
    for i in range(len(sampel_scaled)):
        yield [np.array([sampel_scaled[i]], dtype=np.float32)]

# ==========================================
# 3. PROSES KONVERSI & KUANTISASI
# ==========================================
print("Mempersiapkan konverter TensorFlow Lite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Mengatur mode optimasi untuk Kuantisasi
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen

# Mewajibkan semua operasi matematika diubah ke bilangan bulat 8-bit (INT8)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8  
converter.inference_output_type = tf.int8 

print("Mulai mengonversi... (Ini mungkin memakan waktu beberapa detik)")
tflite_quant_model = converter.convert()

# ==========================================
# 4. SIMPAN MODEL TFLITE
# ==========================================
nama_file_tflite = str(ROOT / "models/sensor/model_mandor_quant.tflite")
with open(nama_file_tflite, 'wb') as f:
    f.write(tflite_quant_model)
    
print(f"Berhasil! Model khusus siap di-compile: {nama_file_tflite}")