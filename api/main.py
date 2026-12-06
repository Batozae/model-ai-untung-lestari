"""Layanan model (FastAPI). Dijalankan:  uvicorn api.main:app --reload
Dokumentasi interaktif (Swagger): http://127.0.0.1:8000/docs"""
import os
from functools import lru_cache
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from genai.explain import explain

MODEL_PATH = os.getenv("MODEL_PATH", "models/rendemen_model.joblib")

app = FastAPI(title="Layanan Model UD Untung Lestari", version="v0")


@lru_cache(maxsize=1)
def _art() -> dict:
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model belum tersedia di server.")


def _prediksi(art: dict, harga: float) -> float:
    x = pd.DataFrame({"harga_beli_kg": [harga]})
    return float(art["model"].predict(x)[0])


class PrediksiIn(BaseModel):
    harga_beli_kg: float = Field(gt=0, description="Harga beli gabah per kg (Rp.)")


class RankIn(BaseModel):
    harga_beli_kg: float = Field(gt=0)
    top_k: int = Field(3, ge=1, le=10)


class ExplainIn(BaseModel):
    hasil: dict


def _peringatan(art: dict, harga: float) -> Optional[str]:
    if harga < art["harga_min"] or harga > art["harga_max"]:
        return (f"Harga di luar rentang data latih (Rp{art['harga_min']:.0f}-"
                f"Rp{art['harga_max']:.0f}); prediksi kurang bisa diandalkan.")
    return None


@app.get("/health")
def health():
    ok = os.path.exists(MODEL_PATH)
    art = _art() if ok else {}
    return {"status": "ok" if ok else "model_tidak_ada",
            "model_version": art.get("model_version"), "data_basis": art.get("data_basis")}


@app.post("/v1/predict-rendemen")
def predict(body: PrediksiIn):
    art = _art()
    p = _prediksi(art, body.harga_beli_kg)
    m = 1.96 * art["rmse_cv"]
    return {"prediksi_rendemen": round(p, 4),
            "rentang_95": [round(p - m, 4), round(p + m, 4)],
            "peringatan": _peringatan(art, body.harga_beli_kg),
            "model_version": art["model_version"], "data_basis": art["data_basis"]}


@app.post("/v1/rank-pengepul")
def rank(body: RankIn):
    art = _art()
    base = _prediksi(art, body.harga_beli_kg)
    baris = []
    for nama, e in art["efek_pengepul"].items():
        baris.append({"pengepul": nama, "n_nota": e["n"],
                      "prediksi_rendemen": round(base + e["efek"], 4),
                      "ci95_efek": [round(e["efek"] - 1.96 * e["se"], 4),
                                    round(e["efek"] + 1.96 * e["se"], 4)]})
    baris.sort(key=lambda r: r["prediksi_rendemen"], reverse=True)
    for i, r in enumerate(baris, 1):
        r["rank"] = i
    # "Bermakna" hanya jika batas bawah CI peringkat 1 melampaui batas atas CI semua yang lain.
    bermakna = len(baris) > 1 and baris[0]["ci95_efek"][0] > max(r["ci95_efek"][1] for r in baris[1:])
    return {"ranking": baris[: body.top_k],
            "selisih_bermakna": bool(bermakna),
            "catatan": (None if bermakna else
                        "Selisih antar pengepul belum jelas secara statistik."),
            "harga_beli_kg": body.harga_beli_kg,
            "peringatan": _peringatan(art, body.harga_beli_kg),
            "model_version": art["model_version"], "data_basis": art["data_basis"]}


@app.post("/v1/explain")
def explain_endpoint(body: ExplainIn):
    return explain(body.hasil)