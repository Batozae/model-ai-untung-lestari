"""
Validasi tambahan model (jalankan setelah train_final)

1. Tuning alpha Ridge.
2. Kualitas peringkat pengepul dibanding kunci jawaban data sintetis.
3. Pemulihan kemiringan harga yang ditanam.
4. Cakupan rentang 95% pada data uji.

Kunci jawaban (data/processed/dasar_sintetis.csv) hanya dipakai di sini, tidak pernah jadi fitur.
Konstanta berasal dari parameter notebook Data Science (rendemen_dasar, rendemen_kemiringan_harga).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error as mae
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import load_synthetic, split

DASAR = Path("data/processed/dasar_sintetis.csv")
REND_DASAR, SLOPE_TANAM, Z = 0.667, 7e-5, 1.96


def tuning_alpha(tr, va, te):
    pre = lambda: ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), ["pengepul"]),
                                     ("n", StandardScaler(), ["harga_beli_kg"])])
    cols = ["pengepul", "harga_beli_kg"]
    rows = []
    for a in (0.01, 0.1, 1, 10, 100, 1000):
        m = make_pipeline(pre(), Ridge(a)).fit(tr[cols], tr.rendemen)
        rows.append({"alpha": a,
                     "MAE_val": mae(va.rendemen, m.predict(va[cols])) * 100,
                     "MAE_test": mae(te.rendemen, m.predict(te[cols])) * 100})
    t = pd.DataFrame(rows)
    t["terbaik_di_val"] = t.MAE_val == t.MAE_val.min()
    return t


def kualitas_peringkat(model, meta):
    dasar = pd.read_csv(DASAR).set_index("pengepul")
    nama = list(meta["harga_tipikal"])
    h = np.array([meta["harga_tipikal"][n] for n in nama])
    pred = model.predict(pd.DataFrame({"pengepul": nama, "harga_beli_kg": h}))
    biaya_model = pd.Series(h / pred, index=nama)
    rend_benar = REND_DASAR + dasar.loc[nama, "efek_rendemen_tanam"]
    biaya_benar = dasar.loc[nama, "harga_beli_rata_tanam"] / rend_benar
    tau, _ = kendalltau(biaya_model, biaya_benar)
    rho, _ = spearmanr(biaya_model, biaya_benar)
    top = lambda s, k: set(s.sort_values().index[:k])
    return {
        "spearman": float(rho), "kendall_tau": float(tau),
        "top1_cocok": bool(top(biaya_model, 1) == top(biaya_benar, 1)),
        "top3_irisan": len(top(biaya_model, 3) & top(biaya_benar, 3)),
        "mae_rendemen_pengepul_poin": float(np.mean(np.abs(pred - rend_benar.values)) * 100),
        "mae_biaya_pengepul_rp": float(np.mean(np.abs(biaya_model - biaya_benar))),
        "urutan_model": list(biaya_model.sort_values().index),
        "urutan_benar": list(biaya_benar.sort_values().index),
    }


def kemiringan_harga(model):
    ct, ridge = model.steps[0][1], model.steps[-1][1]
    skala = ct.named_transformers_["n"].scale_[0]
    return float(ridge.coef_[-1] / skala)


def cakupan_rentang(model, meta, te):
    p = model.predict(te[meta["fitur"]])
    sd = meta["sd_galat_rendemen"]
    return float(np.mean((te.rendemen >= p - Z * sd) & (te.rendemen <= p + Z * sd)))


if __name__ == "__main__":
    df = load_synthetic()
    tr, va, te = split(df)
    meta = json.load(open("models/meta.json", encoding="utf-8"))
    model = joblib.load("models/rendemen_model.joblib")

    print("== 1. Tuning alpha Ridge (pilih di validasi) ==")
    t = tuning_alpha(tr, va, te)
    print(t.round(4).to_string(index=False))

    hasil = {"kemiringan_harga_model": kemiringan_harga(model),
             "kemiringan_harga_ditanam": SLOPE_TANAM,
             "cakupan_rentang_95_test": cakupan_rentang(model, meta, te)}
    if DASAR.exists():
        hasil["peringkat"] = kualitas_peringkat(model, meta)
    else:
        print("\n(dasar_sintetis.csv tidak ada; bagian peringkat dilewati)")

    print("\n== 2-4. Validasi terhadap kunci jawaban dan rentang ==")
    print(json.dumps(hasil, indent=2, ensure_ascii=False))
    t.round(4).to_csv("models/tuning_alpha.csv", index=False)
    json.dump(hasil, open("models/validasi.json", "w"), indent=2, ensure_ascii=False)