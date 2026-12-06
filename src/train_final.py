"""Model final pada data asli (n=93), artefak siap disimpan.
Model terpilih: ridge_harga, Label: indikatif, n kecil."""
import joblib
import numpy as np

from src.data import FEATURES, TARGET, load_real
from src.evaluate import cv_real
from src.pipeline import make_models

MIN_NOTA = 5      # pengepul dengan < 5 nota tidak diperingkat
SHRINK_K = 10     # penyusutan efek pengepul ke 0: n / (n + K)
OUT = "models/rendemen_model.joblib"


def main():
    real = load_real()
    model = make_models()["ridge_harga"].fit(real[FEATURES], real[TARGET])
    resid = real[TARGET] - model.predict(real[FEATURES])
    sd = float(resid.std(ddof=1))

    efek = {}
    for nama, g in real.assign(resid=resid).groupby("pengepul"):
        n = len(g)
        if n < MIN_NOTA:
            continue
        w = n / (n + SHRINK_K)
        efek[nama] = {"n": n, "efek": float(w * g["resid"].mean()), "se": float(w * sd / np.sqrt(n))}

    cv = cv_real(real, n_repeats=20)
    artefak = {
        "model": model,
        "model_version": "v0-indikatif",
        "data_basis": "asli_indikatif",
        "n_latih": int(len(real)),
        "harga_min": float(real["harga_beli_kg"].min()),
        "harga_max": float(real["harga_beli_kg"].max()),
        "rmse_cv": float(cv.loc["ridge_harga", "RMSE"]) / 100,
        "mae_cv": float(cv.loc["ridge_harga", "MAE"]) / 100,
        "efek_pengepul": efek,
        "min_nota": MIN_NOTA,
    }
    joblib.dump(artefak, OUT)
    print(f"Tersimpan: {OUT} | n={len(real)} | Peringkat pengepul: {list(efek)}")


if __name__ == "__main__":
    main()