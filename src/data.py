"""Pemuatan data sintetis. Data asli tidak dipakai di alur sistem."""
from pathlib import Path
import pandas as pd

PATH = Path("data/processed/dataset_sintetis_rendemen.csv")
TARGET = "rendemen"
CAT = ["pengepul"]
NUM = ["harga_beli_kg"]
FEATURES = CAT + NUM

def load_synthetic(path=PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    assert (df["sumber"] == "Sintetis").all(), "Ada baris non-sintetis"
    assert not df[FEATURES + [TARGET]].isna().any().any()
    return df

def split(df):
    """Memakai kolom `split` dari Data Science (urut waktu 70/15/15)."""
    return (df[df.split == "train"].copy(),
            df[df.split == "validasi"].copy(),
            df[df.split == "test"].copy())

def harga_tipikal(df) -> pd.Series:
    """Harga tiap pengepul: untuk Mode 1 dan isian Mode 2."""
    return df.groupby("pengepul")["harga_beli_kg"].mean().round(0)