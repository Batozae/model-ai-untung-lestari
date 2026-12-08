"""API rekomendasi pengepul UD Untung Lestari (kontrak v1). Basis data: SINTETIS."""
import json
from contextlib import asynccontextmanager
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

def rp(x):
    return "Rp" + f"{x:,.0f}".replace(",", ".")

PERINGATAN = ("DATA SIMULASI: angka ini berasal dari data contoh buatan, bukan data usaha "
              "UD Untung Lestari. Pakai sebagai gambaran, bukan patokan pasti.")
Z = 1.96
S = {}


@asynccontextmanager
async def lifespan(app):
    try:
        S["model"] = joblib.load("models/rendemen_model.joblib")
        S["meta"] = json.load(open("models/meta.json", encoding="utf-8"))
    except FileNotFoundError:
        S.clear()
    yield


app = FastAPI(title="Rekomendasi Pengepul UD Untung Lestari", version="1.0", lifespan=lifespan)


def _siap():
    if not S:
        raise HTTPException(503, "Layanan prediksi belum siap. Coba lagi sebentar lagi.")
    return S["model"], S["meta"]


def _prediksi(model, meta, pengepul, harga):
    X = pd.DataFrame({"pengepul": pengepul, "harga_beli_kg": harga})
    return model.predict(X[meta["fitur"]])


def _cek_pengepul(meta, nama):
    if nama not in meta["harga_tipikal"]:
        raise HTTPException(422, f"Pengepul '{nama}' tidak ada dalam daftar.")


def _catatan_harga(meta, harga):
    if harga < meta["harga_min"] or harga > meta["harga_max"]:
        return (f"Harga {rp(harga)} jauh dari harga yang ada di data contoh "
                f"({rp(meta['harga_min'])} sampai {rp(meta['harga_max'])}), "
                "jadi hasilnya kurang bisa dipercaya.")
    return None


class PrediksiIn(BaseModel):
    pengepul: str
    harga_beli_kg: float = Field(gt=3000, lt=15000)


class Penawaran(BaseModel):
    pengepul: str
    harga_beli_kg: float = Field(gt=3000, lt=15000)


class RankIn(BaseModel):
    penawaran: Optional[list[Penawaran]] = None
    urut: Literal["biaya", "rendemen"] = "biaya"
    top_k: Optional[int] = Field(default=None, ge=1, le=50)


class ExplainIn(BaseModel):
    hasil: dict


@app.get("/health")
def health():
    ok = bool(S)
    return {"status": "ok" if ok else "model_tidak_tersedia",
            "model_version": S["meta"]["model_version"] if ok else None,
            "data_basis": "sintetis"}


@app.get("/v1/pengepul")
def daftar_pengepul():
    _, meta = _siap()
    return {"pengepul": [{"pengepul": p, "harga_tipikal": h, "n_nota": meta["n_nota"][p]}
                         for p, h in meta["harga_tipikal"].items()],
            "model_version": meta["model_version"], "data_basis": "sintetis",
            "peringatan": PERINGATAN}


@app.post("/v1/predict-rendemen")
def predict_rendemen(x: PrediksiIn):
    """Prediksi satu nota: rentang memakai SD keliru per nota (lebar)."""
    model, meta = _siap()
    _cek_pengepul(meta, x.pengepul)
    p = float(_prediksi(model, meta, [x.pengepul], [x.harga_beli_kg])[0])
    sd = meta["sd_galat_rendemen"]
    return {"pengepul": x.pengepul, "harga_beli_kg": x.harga_beli_kg,
            "prediksi_rendemen": round(p, 4),
            "rentang_95": [round(p - Z * sd, 4), round(p + Z * sd, 4)],
            "catatan": _catatan_harga(meta, x.harga_beli_kg),
            "peringatan": PERINGATAN, "model_version": meta["model_version"],
            "data_basis": "sintetis"}


@app.post("/v1/rank-pengepul")
def rank_pengepul(x: RankIn):
    """Peringkat: rentang memakai kesalahan baku rata-rata pengepul (SD keliru / akar n)."""
    model, meta = _siap()
    harga = dict(meta["harga_tipikal"])
    sumber = {p: "tipikal" for p in harga}
    if x.penawaran:
        dilihat = set()
        for t in x.penawaran:
            _cek_pengepul(meta, t.pengepul)
            if t.pengepul in dilihat:
                raise HTTPException(422, f"Pengepul '{t.pengepul}' diisi dua kali.")
            dilihat.add(t.pengepul)
            harga[t.pengepul], sumber[t.pengepul] = t.harga_beli_kg, "input"

    nama = list(harga)
    h = np.array([harga[n] for n in nama], dtype=float)
    r = _prediksi(model, meta, nama, h)
    se = meta["sd_galat_rendemen"] / np.sqrt([meta["n_nota"][n] for n in nama])
    biaya = h / r
    bawah, atas = h / (r + Z * se), h / (r - Z * se)

    baris = [{"pengepul": n, "harga_beli_kg": float(h[i]), "sumber_harga": sumber[n],
              "prediksi_rendemen": round(float(r[i]), 4),
              "biaya_per_kg_pk": round(float(biaya[i])),
              "rentang_biaya": [round(float(bawah[i])), round(float(atas[i]))]}
             for i, n in enumerate(nama)]
    baris.sort(key=lambda b: b["biaya_per_kg_pk"] if x.urut == "biaya" else -b["prediksi_rendemen"])
    terbaik = min(baris, key=lambda b: b["biaya_per_kg_pk"])
    for i, b in enumerate(baris, 1):
        b["rank"] = i
        b["setara_terbaik"] = b["rentang_biaya"][0] <= terbaik["rentang_biaya"][1]
    lain = [b for b in baris if b is not terbaik]
    bermakna = bool(lain) and all(b["rentang_biaya"][0] > terbaik["rentang_biaya"][1] for b in lain)
    n_setara = sum(b["setara_terbaik"] for b in baris)
    catatan = ("Pengepul terbaik jelas lebih murah dari yang lain." if bermakna else
               f"Selisih biaya {n_setara} pengepul terbaik masih terlalu kecil untuk dipastikan. "
               "Pilih saja yang paling cocok, misalnya yang paling dekat atau paling sering "
               "memberi harga bagus.")
    catatan_harga = [c for c in (_catatan_harga(meta, t.harga_beli_kg)
                                 for t in (x.penawaran or [])) if c]
    if x.top_k:
        baris = baris[: x.top_k]
    return {"urut": x.urut, "ranking": baris, "selisih_bermakna": bermakna, "catatan": catatan,
            "catatan_harga": catatan_harga, "peringatan": PERINGATAN,
            "biaya_belum_termasuk": "biaya operasional lain (misalnya pelet dan pengangkutan)",
            "model_version": meta["model_version"], "data_basis": "sintetis"}


def _template(hasil: dict) -> str:
    r = hasil.get("ranking") or []
    if not r:
        return "Belum ada hasil yang bisa dijelaskan."
    b = min(r, key=lambda z: z["biaya_per_kg_pk"])
    return (f"Menurut simulasi, {b['pengepul']} paling murah, sekitar {rp(b['biaya_per_kg_pk'])} "
            f"untuk setiap kg padi pecah kulit. {hasil.get('catatan', '')} "
            "Ini hanya perkiraan dari data contoh.")


@app.post("/v1/explain")
def explain(x: ExplainIn):
    """Selalu 200. genai.explain.explain() mengembalikan dict {penjelasan, sumber} dan
    sudah punya template cadangan sendiri; _template di sini hanya jaring pengaman terakhir."""
    try:
        from genai.explain import explain as gen_explain
        out = gen_explain(x.hasil)
        if isinstance(out, dict) and out.get("penjelasan"):
            return {"penjelasan": out["penjelasan"], "sumber": out.get("sumber", "template"),
                    "data_basis": "sintetis"}
    except Exception:
        pass
    return {"penjelasan": _template(x.hasil), "sumber": "template", "data_basis": "sintetis"}