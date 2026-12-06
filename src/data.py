"""Pemuatan dan penyaringan data."""
import pandas as pd

TARGET = "rendemen"
FEATURES = ["pengepul", "harga_beli_kg", "oven", "berat_kg"]
CAT = ["pengepul", "oven"]
NUM = ["harga_beli_kg", "berat_kg"]

REAL_PATH = "data/raw/Data Asli UD Untung Lestari.xlsx"
SYN_PATH = "data/processed/Data Sintetis UD Untung Lestari.xlsx"


def load_real(path=REAL_PATH):
    """93 nota tunggal yang layak (data operasional nyata UD Untung Lestari)."""
    df = pd.read_excel(path, sheet_name="Data Bersih")
    cat = df["catatan_kualitas"].fillna("")
    df = df[
        (df["tipe_nota"] == "Tunggal")
        & df["nama_asli"].notna()
        & df[TARGET].notna()
        & ~cat.str.contains("tanda_plus")  # baris Pak Sumbi yang bermasalah (dikecualikan oleh pihak Data Science)
    ].copy()
    df = df.rename(columns={"nama_asli": "pengepul"})
    df["outlier"] = df["catatan_kualitas"].fillna("").str.contains("outlier_rendemen")
    df["sumber"] = "Asli"
    return df.reset_index(drop=True)


def load_synthetic(path=SYN_PATH):
    """1.500 baris sintetis untuk uji pipeline/layanan, belum kesimpulan."""
    df = pd.read_excel(path, sheet_name="Data Sintesis")
    df["outlier"] = df["catatan_kualitas"].fillna("") == "outlier_rendemen"
    return df.sort_values("tanggal").reset_index(drop=True)


def split_time(df, train=0.70, valid=0.15):
    """Pembagian berurut waktu: 70/15/15 untuk data sintetis."""
    n = len(df)
    a, b = int(n * train), int(n * (train + valid))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]