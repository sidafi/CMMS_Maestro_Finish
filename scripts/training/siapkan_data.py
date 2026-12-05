from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import pandas as pd

# 1. Memuat data dari masing-masing CSV
# Pastikan nama kolom di ketiga file ini sama persis (misal: arus, suhu, rpm, getaran)
df_normal = pd.read_csv(str(ROOT / "data/sensor/Data_Normal.csv"))
df_warning = pd.read_csv(str(ROOT / "data/sensor/Data_Warning.csv"))
df_kritis = pd.read_csv(str(ROOT / "data/sensor/Data_Kritis.csv"))

# 2. Memberikan label numerik untuk target klasifikasi AI
df_normal['label'] = 0
df_warning['label'] = 1
df_kritis['label'] = 2

# 3. Menggabungkan semua data menjadi satu dataset utuh
df_gabungan = pd.concat([df_normal, df_warning, df_kritis], ignore_index=True)

# 4. Mengacak data (shuffle)
# Ini sangat penting agar saat AI dilatih, ia tidak menghafal pola berurutan
df_gabungan = df_gabungan.sample(frac=1, random_state=42).reset_index(drop=True)

# 5. Menyimpan dataset gabungan 
df_gabungan.to_csv(str(ROOT / "data/sensor/dataset_konveyor.csv"), index=False)
print("Dataset berhasil digabung, dilabeli, dan disimpan sebagai 'data/sensor/dataset_konveyor.csv'!")

# Menampilkan 5 baris pertama untuk pengecekan
print(df_gabungan.head())