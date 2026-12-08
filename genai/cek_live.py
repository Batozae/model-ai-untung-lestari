"""Cek explain() dengan API Gemini asli (butuh GENAI_API_KEY di .env).
Jalankan dari root repo:  python -m genai.cek_live
Bukan bagian dari pytest supaya uji otomatis tidak memakai kuota.
"""
import logging
import time

from genai import test_explain as contoh
from genai.explain import _cfg, explain

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

KASUS = {
    "v0, selisih belum bermakna": contoh.V0_TIDAK_BERMAKNA,
    "v0, selisih bermakna": contoh.V0_BERMAKNA,
    "v0, harga di luar rentang": contoh.V0_DI_LUAR_RENTANG,
    "v1, biaya per kg": contoh.V1,
    "tanpa pengepul": contoh.KOSONG,
}

if __name__ == "__main__":
    cfg = _cfg()
    print(f"model: {cfg['model']} | api key terisi: {bool(cfg['api_key'])}\n")
    for nama, hasil in KASUS.items():
        mulai = time.monotonic()
        out = explain(hasil)
        print(f"[{nama}] sumber={out['sumber']} ({time.monotonic() - mulai:.1f} s)")
        print(out["penjelasan"], "\n")
        time.sleep(5)  # jaga-jaga batas request per menit tier gratis
