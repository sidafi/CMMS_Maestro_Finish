# ==========================================================
# MANDOR AI
# PROGRAM TRAINING FINAL
# ==========================================================
#
# DATASET:
#   Data_Normal_Final.csv  -> label 0
#   Data_Warning_Final.csv -> label 1
#   Data_Kritis_Final.csv  -> label 2
#
# FITUR:
#   arus
#   suhu
#   rpm
#   getaran
#
# OUTPUT:
#   model_mandor.h5
#   model_ I You are, I need Di di apa, Di press, terus di spasi. one is the one that was used in The Yeah, I got That's what I want Where This No, Itu si- urang kira si Ubi teh dulu bakal jadi Eh, non, Mapres.
#   model_mandor_quant.tflite
#   scaler_coral.pkl
#   training_history.csv
#   evaluasi_test.csv
#
# ==========================================================

from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================================
# TENSORFLOW
# ==========================================================

try:
    import tensorflow as tf
except ImportError:
    print()
    print("=" * 70)
    print("ERROR: TensorFlow belum terinstall.")
    print("=" * 70)
    print()
    print("Install TensorFlow terlebih dahulu:")
    print()
    print("pip install tensorflow==2.10.1")
    print()
    sys.exit(1)


# ==========================================================
# KONFIGURASI
# ==========================================================

BASE_DIR = Path(__file__).resolve().parents[2]

# ----------------------------------------------------------
# NAMA FILE DATASET FINAL
# ----------------------------------------------------------

DATA_NORMAL = BASE_DIR / "data/sensor/Data_Normal.csv"
DATA_WARNING = BASE_DIR / "data/sensor/Data_Warning.csv"
DATA_KRITIS = BASE_DIR / "data/sensor/Data_Kritis.csv"

# ----------------------------------------------------------
# FITUR
# ----------------------------------------------------------

FEATURES = [
    "arus",
    "suhu",
    "rpm",
    "getaran"
]

# ----------------------------------------------------------
# LABEL
# ----------------------------------------------------------

LABEL_NORMAL = 0
LABEL_WARNING = 1
LABEL_KRITIS = 2

CLASS_NAMES = {
    0: "NORMAL",
    1: "WARNING",
    2: "KRITIS"
}

# ----------------------------------------------------------
# TRAINING
# ----------------------------------------------------------

RANDOM_STATE = 42

TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20

EPOCHS = 100
BATCH_SIZE = 32

# ----------------------------------------------------------
# OUTPUT
# ----------------------------------------------------------

MODEL_H5 = BASE_DIR / "models/sensor/model_mandor.h5"

MODEL_TFLITE_FLOAT = (
    BASE_DIR / "models/sensor/model_mandor_float32.tflite"
)

MODEL_TFLITE_QUANT = (
    BASE_DIR / "models/sensor/model_mandor_quant.tflite"
)

SCALER_FILE = BASE_DIR / "models/sensor/scaler_coral.pkl"

HISTORY_FILE = (
    BASE_DIR / "reports/sensor_training/training_history.csv"
)

EVALUATION_FILE = (
    BASE_DIR / "reports/sensor_training/evaluasi_test.csv"
)


# ==========================================================
# FUNGSI HEADER
# ==========================================================

def print_header(text):

    print()
    print("=" * 70)
    print(text)
    print("=" * 70)


# ==========================================================
# FUNGSI MENCARI KOLOM
# ==========================================================

def find_column(df, candidates):

    normalized = {}

    for column in df.columns:

        key = (
            str(column)
            .strip()
            .lower()
            .replace(" ", "_")
        )

        normalized[key] = column

    for candidate in candidates:

        key = (
            candidate
            .strip()
            .lower()
            .replace(" ", "_")
        )

        if key in normalized:
            return normalized[key]

    return None


# ==========================================================
# MEMBACA DATASET
# ==========================================================

def load_dataset(path, expected_label):

    if not path.exists():

        raise FileNotFoundError(
            f"\nFile tidak ditemukan:\n{path}\n"
        )

    print()
    print("-" * 70)
    print(f"Membaca dataset : {path.name}")
    print("-" * 70)

    # ------------------------------------------------------
    # COBA BACA DENGAN HEADER
    # ------------------------------------------------------

    df = pd.read_csv(path)

    required_found = True

    for feature in FEATURES:

        if find_column(df, [feature]) is None:

            required_found = False
            break

    # ------------------------------------------------------
    # JIKA TIDAK ADA HEADER
    # ------------------------------------------------------

    if not required_found:

        df = pd.read_csv(
            path,
            header=None
        )

        if df.shape[1] < 8:

            raise ValueError(
                f"{path.name} memiliki "
                f"{df.shape[1]} kolom.\n"
                "Dataset membutuhkan minimal 8 kolom."
            )

        # Format dataset MANDOR AI
        #
        # 0 timestamp
        # 1 status
        # 2 arus
        # 3 suhu
        # 4 dummy
        # 5 rpm
        # 6 getaran
        # 7 label

        df = df.iloc[:, :8].copy()

        df.columns = [
            "timestamp",
            "status",
            "arus",
            "suhu",
            "dummy",
            "rpm",
            "getaran",
            "label"
        ]

    # ------------------------------------------------------
    # CARI KOLOM FITUR
    # ------------------------------------------------------

    feature_columns = {}

    for feature in FEATURES:

        column = find_column(
            df,
            [feature]
        )

        if column is None:

            raise ValueError(
                f"Kolom '{feature}' tidak ditemukan "
                f"pada {path.name}"
            )

        feature_columns[feature] = column

    # ------------------------------------------------------
    # CARI KOLOM LABEL
    # ------------------------------------------------------

    label_column = find_column(
        df,
        [
            "label",
            "kelas",
            "class",
            "target",
            "status_label"
        ]
    )

    # Jika file tidak mempunyai kolom label,
    # gunakan label berdasarkan nama dataset.
    if label_column is None:

        df["label"] = expected_label

        label_column = "label"

    # ------------------------------------------------------
    # BUAT DATAFRAME MODEL
    # ------------------------------------------------------

    data = pd.DataFrame()

    for feature in FEATURES:

        data[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    # ------------------------------------------------------
    # KONVERSI LABEL
    # ------------------------------------------------------

    def convert_label(value):

        if pd.isna(value):
            return np.nan

        text = str(value).strip().upper()

        if text == "NORMAL":
            return 0

        if text == "WARNING":
            return 1

        if text in ["KRITIS", "CRITICAL"]:
            return 2

        if text in ["0", "1", "2"]:
            return int(text)

        try:

            number = int(float(text))

            if number in [0, 1, 2]:
                return number

        except Exception:
            pass

        return np.nan

    data["label"] = (
        df[label_column]
        .apply(convert_label)
    )

    # ------------------------------------------------------
    # BUANG DATA INVALID
    # ------------------------------------------------------

    before = len(data)

    data = data.dropna(
        subset=FEATURES + ["label"]
    ).copy()

    after = len(data)

    removed = before - after

    if removed > 0:

        print(
            f"Data invalid dibuang : {removed}"
        )

    data["label"] = (
        data["label"]
        .astype(int)
    )

    # ------------------------------------------------------
    # CEK LABEL
    # ------------------------------------------------------

    wrong_label = (
        data["label"] != expected_label
    )

    if wrong_label.any():

        found = (
            data.loc[
                wrong_label,
                "label"
            ]
            .value_counts()
            .to_dict()
        )

        raise ValueError(
            "\nLABEL DATASET SALAH!\n"
            f"File       : {path.name}\n"
            f"Seharusnya : {expected_label}\n"
            f"Ditemukan  : {found}\n\n"
            "Periksa kolom label dataset."
        )

    # ------------------------------------------------------
    # INFORMASI DATASET
    # ------------------------------------------------------

    print(
        f"Jumlah data : {len(data)}"
    )

    print(
        f"Label       : "
        f"{expected_label} "
        f"({CLASS_NAMES[expected_label]})"
    )

    print()

    print(
        f"Arus       : "
        f"{data['arus'].min():.3f} "
        f"- "
        f"{data['arus'].max():.3f}"
    )

    print(
        f"Suhu       : "
        f"{data['suhu'].min():.3f} "
        f"- "
        f"{data['suhu'].max():.3f}"
    )

    print(
        f"RPM        : "
        f"{data['rpm'].min():.3f} "
        f"- "
        f"{data['rpm'].max():.3f}"
    )

    print(
        f"Getaran    : "
        f"{data['getaran'].min():.3f} "
        f"- "
        f"{data['getaran'].max():.3f}"
    )

    return data


# ==========================================================
# 1. BACA 3 DATASET
# ==========================================================

print_header(
    "MANDOR AI - TRAINING MODEL FINAL"
)

print(
    "Folder dataset:"
)

print(BASE_DIR)

normal = load_dataset(
    DATA_NORMAL,
    LABEL_NORMAL
)

warning = load_dataset(
    DATA_WARNING,
    LABEL_WARNING
)

kritis = load_dataset(
    DATA_KRITIS,
    LABEL_KRITIS
)


# ==========================================================
# 2. GABUNGKAN DATASET
# ==========================================================

print_header(
    "MENGGABUNGKAN DATASET"
)

df = pd.concat(
    [
        normal,
        warning,
        kritis
    ],
    ignore_index=True
)

print(
    f"Total data : {len(df)}"
)

print()
print("Distribusi kelas:")

class_distribution = (
    df["label"]
    .value_counts()
    .sort_index()
)

for label, count in class_distribution.items():

    print(
        f"  {label} - "
        f"{CLASS_NAMES[label]:8s} : "
        f"{count}"
    )


# ==========================================================
# 3. VALIDASI DATA
# ==========================================================

print_header(
    "VALIDASI DATA"
)

if df["label"].nunique() != 3:

    raise ValueError(
        "Dataset tidak mempunyai 3 kelas lengkap."
    )

if not np.isfinite(
    df[FEATURES].values
).all():

    raise ValueError(
        "Dataset mengandung NaN atau Infinity."
    )

print("Validasi data : OK")


# ==========================================================
# 4. X DAN Y
# ==========================================================

X = (
    df[FEATURES]
    .astype(np.float32)
    .values
)

y = (
    df["label"]
    .astype(np.int32)
    .values
)


# ==========================================================
# 5. TRAIN / TEST SPLIT
# ==========================================================

print_header(
    "MEMBAGI DATA TRAINING"
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)


# ==========================================================
# 6. TRAIN / VALIDATION SPLIT
# ==========================================================

X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_train
)

print(
    f"TRAIN      : {len(X_train)}"
)

print(
    f"VALIDATION : {len(X_val)}"
)

print(
    f"TEST       : {len(X_test)}"
)


# ==========================================================
# 7. STANDARD SCALER
# ==========================================================

print_header(
    "MEMBUAT SCALER"
)

scaler = StandardScaler()

X_train_scaled = (
    scaler
    .fit_transform(X_train)
    .astype(np.float32)
)

X_val_scaled = (
    scaler
    .transform(X_val)
    .astype(np.float32)
)

X_test_scaled = (
    scaler
    .transform(X_test)
    .astype(np.float32)
)


# ----------------------------------------------------------
# SIMPAN SCALER
# ----------------------------------------------------------

with open(
    SCALER_FILE,
    "wb"
) as file:

    pickle.dump(
        scaler,
        file
    )

print(
    f"Scaler disimpan : "
    f"{SCALER_FILE.name}"
)


# ==========================================================
# 8. MEMBUAT MODEL
# ==========================================================

print_header(
    "MEMBUAT MODEL NEURAL NETWORK"
)

tf.keras.backend.clear_session()

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(4,),
        name="sensor_input"
    ),

    tf.keras.layers.Dense(
        32,
        activation="relu",
        name="dense_1"
    ),

    tf.keras.layers.Dense(
        16,
        activation="relu",
        name="dense_2"
    ),

    tf.keras.layers.Dense(
        8,
        activation="relu",
        name="dense_3"
    ),

    tf.keras.layers.Dense(
        3,
        activation="softmax",
        name="output"
    )
])


# ==========================================================
# 9. COMPILE MODEL
# ==========================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


# ==========================================================
# 10. MODEL SUMMARY
# ==========================================================

model.summary()


# ==========================================================
# 11. CALLBACK
# ==========================================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=15,

        restore_best_weights=True,

        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=6,

        min_lr=0.000001,

        verbose=1
    )
]


# ==========================================================
# 12. TRAINING
# ==========================================================

print_header(
    "MULAI TRAINING"
)

history = model.fit(

    X_train_scaled,

    y_train,

    validation_data=(
        X_val_scaled,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    callbacks=callbacks,

    verbose=1
)


# ==========================================================
# 13. SIMPAN HISTORY
# ==========================================================

history_df = pd.DataFrame(
    history.history
)

history_df.to_csv(
    HISTORY_FILE,
    index=False
)

print(
    f"\nHistory disimpan : "
    f"{HISTORY_FILE.name}"
)


# ==========================================================
# 14. EVALUASI MODEL
# ==========================================================

print_header(
    "EVALUASI MODEL"
)

test_loss, test_accuracy = model.evaluate(

    X_test_scaled,

    y_test,

    verbose=0
)

print(
    f"Test Loss     : "
    f"{test_loss:.6f}"
)

print(
    f"Test Accuracy : "
    f"{test_accuracy * 100:.2f}%"
)


# ==========================================================
# 15. PREDIKSI TEST
# ==========================================================

y_probability = model.predict(

    X_test_scaled,

    verbose=0
)

y_pred = np.argmax(
    y_probability,
    axis=1
)


# ==========================================================
# 16. CLASSIFICATION REPORT
# ==========================================================

print_header(
    "CLASSIFICATION REPORT"
)

report = classification_report(

    y_test,

    y_pred,

    labels=[
        0,
        1,
        2
    ],

    target_names=[
        "NORMAL",
        "WARNING",
        "KRITIS"
    ],

    digits=4,

    zero_division=0
)

print(report)


# ==========================================================
# 17. CONFUSION MATRIX
# ==========================================================

print_header(
    "CONFUSION MATRIX"
)

cm = confusion_matrix(

    y_test,

    y_pred,

    labels=[
        0,
        1,
        2
    ]
)

print(
    "                 Prediksi"
)

print(
    "              N       W       K"
)

print(
    f"Aktual N   "
    f"{cm[0,0]:5d} "
    f"{cm[0,1]:7d} "
    f"{cm[0,2]:7d}"
)

print(
    f"Aktual W   "
    f"{cm[1,0]:5d} "
    f"{cm[1,1]:7d} "
    f"{cm[1,2]:7d}"
)

print(
    f"Aktual K   "
    f"{cm[2,0]:5d} "
    f"{cm[2,1]:7d} "
    f"{cm[2,2]:7d}"
)


# ==========================================================
# 18. SIMPAN EVALUASI TEST
# ==========================================================

evaluation = pd.DataFrame(

    X_test,

    columns=FEATURES
)

evaluation["actual"] = y_test

evaluation["predicted"] = y_pred

evaluation["confidence"] = (
    np.max(
        y_probability,
        axis=1
    )
)

evaluation.to_csv(

    EVALUATION_FILE,

    index=False
)

print(
    f"\nEvaluasi disimpan : "
    f"{EVALUATION_FILE.name}"
)


# ==========================================================
# 19. SIMPAN MODEL H5
# ==========================================================

print_header(
    "MENYIMPAN MODEL H5"
)

model.save(
    MODEL_H5
)

print(
    f"Model H5 : "
    f"{MODEL_H5.name}"
)


# ==========================================================
# 20. EXPORT TFLITE FLOAT32
# ==========================================================

print_header(
    "EXPORT TFLITE FLOAT32"
)

converter = (
    tf.lite.TFLiteConverter
    .from_keras_model(model)
)

tflite_float = (
    converter.convert()
)

MODEL_TFLITE_FLOAT.write_bytes(
    tflite_float
)

print(
    f"Berhasil : "
    f"{MODEL_TFLITE_FLOAT.name}"
)


# ==========================================================
# 21. REPRESENTATIVE DATASET
# ==========================================================

def representative_dataset():

    count = min(
        300,
        len(X_train_scaled)
    )

    for i in range(count):

        sample = (
            X_train_scaled[
                i:i + 1
            ]
            .astype(np.float32)
        )

        yield [sample]


# ==========================================================
# 22. QUANTIZATION INT8
# ==========================================================

print_header(
    "EXPORT TFLITE INT8 UNTUK CORAL"
)

converter = (
    tf.lite.TFLiteConverter
    .from_keras_model(model)
)

converter.optimizations = [
    tf.lite.Optimize.DEFAULT
]

converter.representative_dataset = (
    representative_dataset
)

converter.target_spec.supported_ops = [

    tf.lite.OpsSet
    .TFLITE_BUILTINS_INT8
]

converter.inference_input_type = (
    tf.int8
)

converter.inference_output_type = (
    tf.int8
)

tflite_quant = (
    converter.convert()
)

MODEL_TFLITE_QUANT.write_bytes(
    tflite_quant
)

print(
    f"Berhasil : "
    f"{MODEL_TFLITE_QUANT.name}"
)


# ==========================================================
# 23. CEK TFLITE
# ==========================================================

print_header(
    "MEMERIKSA MODEL TFLITE"
)

interpreter = tf.lite.Interpreter(

    model_path=str(
        MODEL_TFLITE_QUANT
    )
)

interpreter.allocate_tensors()

input_details = (
    interpreter
    .get_input_details()
)

output_details = (
    interpreter
    .get_output_details()
)

print(
    "Input:"
)

print(
    input_details
)

print()

print(
    "Output:"
)

print(
    output_details
)

print()

print(
    "Input quantization:"
)

print(
    input_details[0][
        "quantization"
    ]
)

print()

print(
    "Output quantization:"
)

print(
    output_details[0][
        "quantization"
    ]
)


# ==========================================================
# 24. TEST MANUAL
# ==========================================================

print_header(
    "TEST MANUAL MODEL"
)

manual_samples = np.array([

    # NORMAL
    [
        0.40,
        34.0,
        45.0,
        10.0
    ],

    # WARNING
    [
        0.40,
        37.5,
        40.0,
        9.0
    ],

    # KRITIS
    [
        0.80,
        42.0,
        20.0,
        5.5
    ],

], dtype=np.float32)


manual_scaled = (
    scaler
    .transform(
        manual_samples
    )
    .astype(np.float32)
)


manual_probability = (
    model.predict(
        manual_scaled,
        verbose=0
    )
)


for i, values in enumerate(
    manual_samples
):

    predicted_class = int(
        np.argmax(
            manual_probability[i]
        )
    )

    confidence = (
        float(
            np.max(
                manual_probability[i]
            )
        ) * 100
    )

    print()

    print(
        f"Sample {i + 1}"
    )

    print(
        f"  Arus    : "
        f"{values[0]:.2f} A"
    )

    print(
        f"  Suhu    : "
        f"{values[1]:.2f} C"
    )

    print(
        f"  RPM     : "
        f"{values[2]:.2f}"
    )

    print(
        f"  Getaran : "
        f"{values[3]:.2f}"
    )

    print(
        f"  Prediksi: "
        f"{CLASS_NAMES[predicted_class]}"
    )

    print(
        f"  Skor    : "
        f"{confidence:.2f}%"
    )


# ==========================================================
# 25. RINGKASAN FILE
# ==========================================================

print_header(
    "TRAINING SELESAI"
)

outputs = [

    MODEL_H5,

    MODEL_TFLITE_FLOAT,

    MODEL_TFLITE_QUANT,

    SCALER_FILE,

    HISTORY_FILE,

    EVALUATION_FILE

]

for file in outputs:

    if file.exists():

        size_kb = (
            file.stat().st_size
            / 1024
        )

        print(
            f"[OK] {file.name:35s}"
            f"{size_kb:10.1f} KB"
        )

    else:

        print(
            f"[GAGAL] {file.name}"
        )


# ==========================================================
# INFORMASI FINAL
# ==========================================================

print()

print(
    "LABEL:"
)

print(
    "  0 = NORMAL"
)

print(
    "  1 = WARNING"
)

print(
    "  2 = KRITIS"
)

print()

print(
    "FITUR:"
)

print(
    "  arus + suhu + rpm + getaran"
)

print()

print(
    "Model training selesai."
)

print(
    "Gunakan model + scaler hasil training ini"
)

print(
    "secara bersamaan pada program MANDOR AI."
)

print()

print(
    "CATATAN CORAL:"
)

print(
    "Model INT8 perlu dikompilasi dengan"
)

print(
    "Edge TPU Compiler yang sesuai sebelum"
)

print(
    "digunakan sebagai model Edge TPU."
)

print()

print("=" * 70)
print("                    SELESAI")
print("=" * 70)