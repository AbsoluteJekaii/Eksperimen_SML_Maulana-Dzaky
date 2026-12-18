"""
Preprocessing otomatis dataset Telco Customer Churn.

Langkah-langkahnya sama persis dengan notebook Eksperimen_Maulana-Dzaky.ipynb:
1. Memuat data mentah
2. Membersihkan data (drop customerID, konversi TotalCharges, hapus duplikat,
   isi nilai kosong, encoding target)
3. Encoding fitur kategorikal
4. Split train/test (stratified)
5. Standardisasi fitur numerik (fit hanya pada data latih)
6. Menyimpan hasil ke folder telco_churn_preprocessing

Pemakaian:
    python automate_Maulana-Dzaky.py
    python automate_Maulana-Dzaky.py --raw ../telco_churn_raw.csv --out telco_churn_preprocessing
"""
import argparse
import json
import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET = "Churn"
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
RANDOM_STATE = 42
TEST_SIZE = 0.2

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RAW = os.path.join(HERE, "..", "telco_churn_raw.csv")
DEFAULT_OUT = os.path.join(HERE, "telco_churn_preprocessing")


def load_data(path):
    """Memuat dataset mentah dari file CSV."""
    return pd.read_csv(path)


def clean_data(df):
    """Membersihkan data mentah."""
    df = df.copy()

    # customerID hanya pengenal unik, tidak berguna untuk model
    df = df.drop(columns=["customerID"], errors="ignore")

    # TotalCharges terbaca sebagai string karena ada spasi kosong
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )

    # Hapus data duplikat
    df = df.drop_duplicates()

    # Pelanggan baru (tenure 0) belum ditagih, jadi TotalCharges = 0.
    # Sisa nilai kosong (jika ada) diisi median.
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Encoding target
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)

    return df.reset_index(drop=True)


def encode_features(df):
    """Encoding fitur kategorikal menjadi numerik."""
    df = df.copy()
    features = df.drop(columns=[TARGET])
    target = df[TARGET]

    cat_cols = features.select_dtypes(include="object").columns.tolist()

    # Kolom biner Yes/No atau Male/Female dipetakan langsung ke 0/1
    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    multi_cols = []
    for col in cat_cols:
        if set(features[col].unique()) <= set(binary_map):
            features[col] = features[col].map(binary_map)
        else:
            multi_cols.append(col)

    # Kolom dengan banyak kategori memakai one-hot encoding
    features = pd.get_dummies(features, columns=multi_cols, drop_first=True, dtype=int)

    return pd.concat([features, target], axis=1)


def split_and_scale(df):
    """Split train/test lalu standardisasi fitur numerik."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])

    return X_train, X_test, y_train, y_test, scaler


def save_outputs(X_train, X_test, y_train, y_test, scaler, out_dir):
    """Menyimpan data siap latih, scaler, dan daftar kolom fitur."""
    os.makedirs(out_dir, exist_ok=True)

    train = X_train.copy()
    train[TARGET] = y_train.values
    test = X_test.copy()
    test[TARGET] = y_test.values

    train.to_csv(os.path.join(out_dir, "train.csv"), index=False)
    test.to_csv(os.path.join(out_dir, "test.csv"), index=False)
    joblib.dump(scaler, os.path.join(out_dir, "scaler.joblib"))
    with open(os.path.join(out_dir, "feature_columns.json"), "w") as f:
        json.dump(X_train.columns.tolist(), f, indent=2)


def preprocess(raw_path=DEFAULT_RAW, out_dir=DEFAULT_OUT, save=True):
    """Pipeline lengkap. Mengembalikan data yang siap dilatih."""
    df = load_data(raw_path)
    df = clean_data(df)
    df = encode_features(df)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df)

    if save:
        save_outputs(X_train, X_test, y_train, y_test, scaler, out_dir)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocessing Telco Customer Churn")
    parser.add_argument("--raw", default=DEFAULT_RAW, help="Path dataset mentah (CSV)")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Folder output")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = preprocess(args.raw, args.out)
    print(f"Preprocessing selesai. Disimpan di: {os.path.abspath(args.out)}")
    print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
    print(f"Proporsi churn train: {y_train.mean():.3f} | test: {y_test.mean():.3f}")
