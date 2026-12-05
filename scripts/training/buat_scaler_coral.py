from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

def muat_dan_bersihkan_data(nama_file, label_kelas):
    df = pd.read_csv(nama_file, header=None)

    df_bersih = df.iloc[:, [2, 3, 5, 6]].copy()

    df_bersih.columns = [
        'arus',
        'suhu',
        'rpm',
        'getaran'
    ]

    for col in df_bersih.columns:
        df_bersih[col] = pd.to_numeric(
            df_bersih[col],
            errors='coerce'
        )

    df_bersih = df_bersih.dropna()
    df_bersih['label'] = label_kelas

    return df_bersih


print("Memuat data training...")

df_normal = muat_dan_bersihkan_data(
    str(ROOT / "data/sensor/Data_Normal.csv"), 0
)

df_warning = muat_dan_bersihkan_data(
    str(ROOT / "data/sensor/Data_Warning.csv"), 1
)

df_kritis = muat_dan_bersihkan_data(
    str(ROOT / "data/sensor/Data_Kritis.csv"), 2
)

df_gabungan = pd.concat(
    [df_normal, df_warning, df_kritis],
    ignore_index=True
)

df_gabungan = df_gabungan.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

X = df_gabungan[
    ['arus', 'suhu', 'rpm', 'getaran']
].values

y = df_gabungan['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()
scaler.fit(X_train)

# Simpan sebagai file BARU
with open(str(ROOT / "models/sensor/scaler_coral.pkl"), 'wb') as f:
    pickle.dump(scaler, f)

print("\n==========================================")
print("SCALER CORAL BERHASIL DIBUAT")
print("==========================================")

print("Mean:")
print(scaler.mean_)

print("\nScale:")
print(scaler.scale_)

print("\nDisimpan sebagai:")
print(str(ROOT / "models/sensor/scaler_coral.pkl"))