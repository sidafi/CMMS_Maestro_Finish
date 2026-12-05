from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

# ==========================================
# 1. FUNGSI PEMUATAN & PEMBERSIHAN DATA
# ==========================================
def muat_dan_bersihkan_data(nama_file, label_kelas):
    # Membaca CSV tanpa header
    df = pd.read_csv(nama_file, header=None)
    
    # Mengambil indeks kolom yang berisi angka sensor: 
    # [2]=Arus, [3]=Suhu, [5]=RPM, [6]=Getaran
    df_bersih = df.iloc[:, [2, 3, 5, 6]].copy()
    
    # Memberi nama kolom secara internal di dalam Python
    df_bersih.columns = ['arus', 'suhu', 'rpm', 'getaran']
    
    # Memastikan semua data terbaca sebagai angka ukur
    for col in df_bersih.columns:
        df_bersih[col] = pd.to_numeric(df_bersih[col], errors='coerce')
    
    # Menghapus baris yang kosong/rusak (jika ada)
    df_bersih = df_bersih.dropna()
    
    # Menyematkan label AI (0=Normal, 1=Warning, 2=Kritis)
    df_bersih['label'] = label_kelas
    return df_bersih

# ==========================================
# 2. PROSES PENGGABUNGAN DATA
# ==========================================
print("Memuat dan merapikan file CSV asli...")
# Pastikan nama file CSV ini sama persis dengan yang ada di folder Anda
df_normal = muat_dan_bersihkan_data(str(ROOT / "data/sensor/Data_Normal.csv"), 0)
df_warning = muat_dan_bersihkan_data(str(ROOT / "data/sensor/Data_Warning.csv"), 1)
df_kritis = muat_dan_bersihkan_data(str(ROOT / "data/sensor/Data_Kritis.csv"), 2)

# Menggabungkan dan mengacak urutan data agar AI belajar dengan baik
df_gabungan = pd.concat([df_normal, df_warning, df_kritis], ignore_index=True)
df_gabungan = df_gabungan.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"Total data bersih yang siap dilatih: {len(df_gabungan)} baris.\n")

# Memisahkan matriks fitur (X) dan target (y)
X = df_gabungan[['arus', 'suhu', 'rpm', 'getaran']].values 
y = df_gabungan['label'].values 

# ==========================================
# 3. PERSIAPAN PELATIHAN (SPLIT & SCALING)
# ==========================================
# Membagi 80% data untuk latihan, 20% untuk ujian akhir
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardisasi data agar semua nilai sensor memiliki skala yang seimbang
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Menyimpan aturan skala untuk digunakan nanti saat alat berjalan live
with open(str(ROOT / "models/sensor/scaler.pkl"), 'wb') as f:
    pickle.dump(scaler, f)
print("Scaler berhasil disimpan sebagai 'models/sensor/scaler.pkl'\n")

# ==========================================
# 4. MEMBANGUN ARSITEKTUR MODEL
# ==========================================
# Arsitektur ringan yang cocok untuk konversi Edge TPU nantinya
model = tf.keras.Sequential([
    tf.keras.layers.Dense(16, activation='relu', input_shape=(4,)),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')
])

model.compile(optimizer='adam', 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

# ==========================================
# 5. PELATIHAN & EVALUASI
# ==========================================
print("Mulai melatih model AI...")
history = model.fit(X_train_scaled, y_train, 
                    epochs=50, 
                    batch_size=8, 
                    validation_split=0.1)

print("\nMengevaluasi akurasi model pada data testing...")
test_loss, test_acc = model.evaluate(X_test_scaled, y_test)
print(f"Akurasi AI pada data baru: {test_acc * 100:.2f}%\n")

# Menyimpan model mentah dalam format h5
model.save(str(ROOT / "models/sensor/model_mandor.h5"))
print("Model berhasil disimpan sebagai 'models/sensor/model_mandor.h5'")