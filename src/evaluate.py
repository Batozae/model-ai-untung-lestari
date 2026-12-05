"""Evaluasi: repeated 5-fold CV x20 pada data asli; uji berurut waktu pada data sintetis."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RepeatedKFold

from src.data import FEATURES, TARGET, load_real, load_synthetic, split_time
from src.pipeline import SEED, make_models


def rmse(y, p):
    return mean_squared_error(y, p) ** 0.5


def cv_real(df, n_splits=5, n_repeats=20):
    """Skor per model (dalam persen rendemen)."""
    X, y = df[FEATURES], df[TARGET]
    rows = {}
    for name, model in make_models().items():
        mae, rm = [], []
        for tr, te in RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED).split(X):
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            p = m.predict(X.iloc[te])
            mae.append(mean_absolute_error(y.iloc[te], p) * 100)
            rm.append(rmse(y.iloc[te], p) * 100)
        rows[name] = {"MAE": np.mean(mae), "RMSE": np.mean(rm), "MAE_sd_fold": np.std(mae)}
    res = pd.DataFrame(rows).T
    res["perbaikan_MAE_vs_baseline_%"] = (1 - res["MAE"] / res.loc["baseline_rata2", "MAE"]) * 100
    return res.round(3)


def pick_model(res, tol=0.1):
    """Aturan pemilihan: MAE terkecil; jika selisih <tol poin, pilih yang paling sederhana."""
    cand = res.drop(index="baseline_rata2")
    best = cand["MAE"].min()
    return cand[cand["MAE"] <= best + tol].index[0]


def test_synthetic(df):
    """Hanya untuk memeriksa pipeline/layanan."""
    tr, va, te = split_time(df)
    out = {}
    for name, model in make_models().items():
        m = clone(model).fit(tr[FEATURES], tr[TARGET])
        out[name] = {
            "MAE_valid": mean_absolute_error(va[TARGET], m.predict(va[FEATURES])) * 100,
            "MAE_test": mean_absolute_error(te[TARGET], m.predict(te[FEATURES])) * 100,
        }
    return pd.DataFrame(out).T.round(3)


if __name__ == "__main__":
    real = load_real()
    print(f"Data asli layak: {len(real)} nota | outlier: {int(real.outlier.sum())}\n")
    for label, d in [("SEMUA BARIS", real), ("TANPA OUTLIER", real[~real.outlier])]:
        res = cv_real(d)
        print(f"== Data asli, repeated 5-fold x20, {label} (n={len(d)})")
        print(res.to_string())
        print("Model terpilih:", pick_model(res), "\n")
    print("== Data sintetis, uji urut waktu 70/15/15 (hanya cek pipeline)")
    print(test_synthetic(load_synthetic()).to_string())