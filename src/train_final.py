"""Latih model final pada data SINTETIS (train+validasi), simpan artefak."""
import json
import joblib
import numpy as np
from .data import load_synthetic, split, harga_tipikal
from .evaluate import tabel_ablasi, pick_model
from .pipeline import make_model, columns

if __name__ == "__main__":
    df = load_synthetic()
    tr, va, te = split(df)
    R = tabel_ablasi(tr, va, te)
    print(R.round(3).to_string())
    nama = pick_model(R)
    print("Model terpilih:", nama)

    trva = df[df.split != "test"]
    cols = columns(nama)
    m = make_model(nama).fit(trva[cols], trva["rendemen"])
    m_val = make_model(nama).fit(tr[cols], tr["rendemen"])
    sd_galat = float(np.std(va["rendemen"] - m_val.predict(va[cols]), ddof=1))

    meta = {
        "model_version": f"{nama}-sintetis-v1",
        "data_basis": "sintetis",
        "model": nama,
        "fitur": cols,
        "sd_galat_rendemen": sd_galat,
        "harga_tipikal": harga_tipikal(trva).to_dict(),
        "n_nota": trva.groupby("pengepul").size().to_dict(),
        "harga_min": int(trva.harga_beli_kg.min()),
        "harga_max": int(trva.harga_beli_kg.max()),
    }
    joblib.dump(m, "models/rendemen_model.joblib")
    json.dump(meta, open("models/meta.json", "w"), indent=2, ensure_ascii=False)
    R.round(4).to_csv("models/ablasi.csv", index=False)
    print("Tersimpan. SD galat:", round(sd_galat, 4))