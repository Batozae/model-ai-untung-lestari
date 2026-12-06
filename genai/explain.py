"""Penjelasan hasil /v1/rank-pengepul.

Alur:
1. Respons rank diubah jadi lembar FAKTA (angka sudah diformat oleh kode, bukan oleh LLM).
2. LLM (Gemini, lewat API) diminta menjelaskan ulang FAKTA itu saja.
3. Jawaban LLM diperiksa (_cek_jawaban). Bila lolos -> sumber "llm".
4. Bila API key kosong, API lambat/gagal/kuota habis, atau jawaban tidak lolos cek
   -> penjelasan dari _template() dengan sumber "template". Tidak pernah melempar error.

Konfigurasi lewat .env (lihat .env.example): GENAI_API_KEY, GENAI_MODEL,
GENAI_TIMEOUT_S, GENAI_COOLDOWN_S.
"""
from __future__ import annotations

import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv opsional; env var biasa tetap terbaca
    pass

log = logging.getLogger(__name__)

MODEL_DEFAULT = "gemini-3.5-flash-lite"
MAKS_KARAKTER = 1200

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="genai")
_jeda_sampai = 0.0  # setelah kuota habis (429), LLM dilewati sampai waktu ini
_klien = {}


def _cfg() -> dict:
    """Dibaca tiap panggilan supaya .env/env var bisa diganti tanpa restart saat uji."""
    def angka(nama, bawaan):
        try:
            return float(os.getenv(nama, bawaan))
        except ValueError:
            return float(bawaan)

    return {
        "api_key": os.getenv("GENAI_API_KEY", "").strip(),
        "model": os.getenv("GENAI_MODEL", "").strip() or MODEL_DEFAULT,
        "timeout_s": angka("GENAI_TIMEOUT_S", 12),
        "jeda_s": angka("GENAI_COOLDOWN_S", 60),
    }


# ---------------------------------------------------------------- format angka

def _num(x: Any) -> Optional[float]:
    if isinstance(x, bool):
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _pct(x: Any) -> Optional[str]:
    """0.673 -> '67,3%'. Nilai > 1.5 dianggap sudah dalam persen."""
    v = _num(x)
    if v is None:
        return None
    if abs(v) <= 1.5:
        v *= 100
    return f"{v:.1f}".replace(".", ",") + "%"


def _rp(x: Any) -> Optional[str]:
    v = _num(x)
    if v is None:
        return None
    return "Rp" + f"{v:,.0f}".replace(",", ".")


def _rentang_rp(x: Any) -> Optional[str]:
    if isinstance(x, (list, tuple)) and len(x) == 2:
        a, b = _rp(x[0]), _rp(x[1])
        if a and b:
            return f"{a}–{b}"
    return None


def _teks(x: Any) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    return s or None


# ---------------------------------------------------------------- baca hasil rank

def _baris(hasil: dict) -> list[dict]:
    """Normalisasi daftar ranking (v0 dan v1) jadi dict dengan teks siap pakai."""
    rank = hasil.get("ranking")
    if not isinstance(rank, list):
        return []
    out = []
    for i, r in enumerate(rank, 1):
        if not isinstance(r, dict):
            continue
        nama = _teks(r.get("pengepul"))
        if not nama:
            continue
        no = r.get("rank")
        no = int(no) if _num(no) is not None else i
        sumber_harga = r.get("sumber_harga")
        out.append({
            "urutan": no,
            "pengepul": nama,
            "rendemen": _pct(r.get("prediksi_rendemen")),
            "harga": _rp(r.get("harga_beli_kg")),
            "sumber_harga": {"input": "harga tawaran yang diisi",
                             "tipikal": "harga biasanya"}.get(sumber_harga),
            "biaya": _rp(r.get("biaya_per_kg_pk")),
            "rentang_biaya": _rentang_rp(r.get("rentang_biaya")),
            "n_nota": int(r["n_nota"]) if _num(r.get("n_nota")) is not None else None,
        })
    out.sort(key=lambda b: b["urutan"])
    return out


def _rincian(b: dict) -> str:
    bagian = []
    if b["biaya"]:
        s = f"biaya per kg padi pecah kulit sekitar {b['biaya']}"
        if b["rentang_biaya"]:
            s += f" (kisaran {b['rentang_biaya']})"
        bagian.append(s)
    if b["rendemen"]:
        bagian.append(f"perkiraan rendemen {b['rendemen']}")
    if b["harga"]:
        s = f"harga {b['harga']}/kg"
        if b["sumber_harga"]:
            s += f" ({b['sumber_harga']})"
        bagian.append(s)
    if b["n_nota"] is not None:
        bagian.append(f"dari {b['n_nota']} nota")
    return ", ".join(bagian)


def _dasar_urutan(baris: list[dict]) -> str:
    if any(b["biaya"] for b in baris):
        return "biaya per kg padi pecah kulit, dari yang paling kecil"
    return "perkiraan rendemen, dari yang paling tinggi"


def _fakta(hasil: dict) -> str:
    """Lembar FAKTA untuk prompt. Semua angka yang boleh dipakai LLM ada di sini."""
    baris = _baris(hasil)
    t = ["Status data: SIMULASI (data sintetis, bukan catatan asli UD Untung Lestari)."]
    harga = _rp(hasil.get("harga_beli_kg"))
    if harga:
        t.append(f"Harga beli yang dimasukkan: {harga}/kg.")
    if not baris:
        t.append("Daftar pengepul: KOSONG, belum ada pengepul yang bisa dibandingkan.")
    else:
        t.append(f"Urutan dari sistem berdasarkan {_dasar_urutan(baris)}.")
        t.append("Daftar pengepul sesuai urutan sistem:")
        for b in baris:
            rinci = _rincian(b)
            t.append(f"- Urutan {b['urutan']}: {b['pengepul']}" + (f"; {rinci}." if rinci else "."))
    sb = hasil.get("selisih_bermakna")
    if len(baris) > 1:
        if sb is False:
            t.append("Selisih antar pengepul: BELUM BERMAKNA.")
        elif sb is True:
            t.append("Selisih antar pengepul: sudah bermakna menurut data simulasi.")
        else:
            t.append("Selisih antar pengepul: tidak ada keterangan, anggap belum bisa dipastikan.")
    for kunci, label in (("catatan", "Catatan sistem"), ("peringatan", "Peringatan sistem")):
        s = _teks(hasil.get(kunci))
        if s:
            t.append(f"{label}: {s}")
    return "\n".join(t)


# ---------------------------------------------------------------- template

def _template(hasil: dict) -> str:
    if not isinstance(hasil, dict):
        hasil = {}
    baris = _baris(hasil)
    t = ["Ini masih data simulasi, bukan catatan asli UD Untung Lestari, "
         "jadi angkanya hanya perkiraan dan bukan jaminan hasil."]
    if not baris:
        t.append("Belum ada data pengepul yang bisa dibandingkan.")
    else:
        atas = baris[0]
        rinci = _rincian(atas)
        t.append(f"Menurut urutan sistem ({_dasar_urutan(baris)}), urutan pertama adalah "
                 f"{atas['pengepul']}" + (f" dengan {rinci}." if rinci else "."))
        if len(baris) > 1:
            lain = []
            for b in baris[1:]:
                angka = b["biaya"] or b["rendemen"]
                lain.append(f"{b['pengepul']} ({angka})" if angka else b["pengepul"])
            t.append("Berikutnya: " + ", ".join(lain) + ".")
            sb = hasil.get("selisih_bermakna")
            if sb is False:
                t.append("Selisih antar pengepul belum bermakna, jadi urutan ini belum bisa "
                         "dijadikan pegangan utama untuk memilih pengepul.")
            elif sb is True:
                t.append("Selisih antar pengepul sudah cukup jelas di data simulasi ini.")
            else:
                t.append("Belum ada keterangan apakah selisihnya bermakna, jadi urutan ini "
                         "belum bisa dijadikan pegangan utama.")
    peringatan = _teks(hasil.get("peringatan"))
    if peringatan:
        t.append(f"Perhatian: {peringatan}")
    return " ".join(t)


# ---------------------------------------------------------------- prompt

INSTRUKSI = """Kamu membantu Mas Eko, pemilik usaha penggilingan padi UD Untung Lestari, \
membaca hasil perbandingan pengepul gabah dari sistem. Tugasmu hanya menjelaskan ulang FAKTA \
yang diberikan dalam bahasa Indonesia sehari-hari yang sederhana, seperti pegawai yang \
melapor ke pemilik usaha.

Aturan wajib:
1. Pakai hanya angka yang tertulis di FAKTA dan tulis persis sama (termasuk koma dan titik). \
Jangan menghitung, membulatkan, membandingkan selisih angka, atau membuat angka baru.
2. Jangan memilih atau menyarankan pengepul. Jangan pakai kata "terbaik", "sebaiknya", \
"disarankan", atau "pilih". Cukup sampaikan urutan dari sistem.
3. Kalimat pertama wajib menyebut bahwa data ini masih simulasi.
4. Bila FAKTA menulis selisih BELUM BERMAKNA, tulis dengan jelas bahwa selisihnya belum bermakna.
5. Jangan menyebut sebab-akibat. Jangan pakai kata "karena", "akibat", "sehingga", "menyebabkan", \
atau "pengaruh".
6. Jangan menjanjikan hasil. Jangan pakai kata "pasti" atau "dijamin". Sebut angka sebagai perkiraan.
7. Bila ada peringatan atau catatan sistem, sampaikan isinya.
8. Bila daftar pengepul kosong, katakan belum ada pengepul yang bisa dibandingkan.
9. Tulis 3 sampai 5 kalimat dalam satu paragraf. Tanpa judul, tanpa poin-poin, tanpa markdown.
10. Langsung mulai dari isi laporan. Jangan pakai salam atau sapaan seperti "Selamat pagi" atau "Halo".
11. Tulis dengan huruf biasa. Jangan menyalin label huruf kapital dari FAKTA (misalnya BELUM BERMAKNA) dan jangan pakai istilah statistik seperti "secara statistik".
Pakai istilah "padi pecah kulit" dan "pengepul"."""


def _prompt(hasil: dict) -> str:
    return f"FAKTA:\n{_fakta(hasil)}\n\nTulis penjelasannya untuk Mas Eko."


# ---------------------------------------------------------------- cek jawaban LLM

_RE_ANGKA = re.compile(r"\d+(?:[.,]\d+)*")
_KATA_SEBAB = r"karena|sebab|disebabkan|menyebabkan|penyebab|akibat|akibatnya|mengakibatkan|" \
              r"sehingga|berdampak|dampak|pengaruh|berpengaruh|memengaruhi|mempengaruhi|gara-gara"
_KATA_JANJI = r"pasti|dipastikan|dijamin|menjamin|terjamin|garansi"
_KATA_MEMILIH = r"terbaik|sebaiknya|disarankan|sarankan|menyarankan|rekomendasikan|" \
                r"direkomendasikan|pilihlah|pilih"


def _kata_terlarang(jawaban: str, fakta: str, pola: str) -> list[str]:
    """Kata terlarang di jawaban yang tidak berasal dari teks sistem (FAKTA)."""
    ada = set(re.findall(rf"\b(?:{pola})\b", jawaban.lower()))
    return sorted(k for k in ada if not re.search(rf"\b{re.escape(k)}\b", fakta.lower()))


def _cek_jawaban(jawaban: str, hasil: dict) -> Optional[str]:
    """None bila lolos; selain itu alasan penolakan (untuk log)."""
    if not jawaban or len(jawaban) < 40:
        return "jawaban kosong/terlalu pendek"
    if len(jawaban) > MAKS_KARAKTER:
        return "jawaban terlalu panjang"
    if jawaban[-1] not in ".!":
        return "jawaban terpotong"
    if "?" in jawaban or re.search(r"\b(fact|rule|fakta)\b", jawaban.lower()):
        return "jawaban berisi catatan internal"
    fakta = _fakta(hasil)
    angka_boleh = set(_RE_ANGKA.findall(fakta))
    asing = [a for a in _RE_ANGKA.findall(jawaban) if a not in angka_boleh]
    if asing:
        return f"angka tidak ada di FAKTA: {asing}"
    if "simulasi" not in jawaban.lower():
        return "tidak menyebut simulasi"
    if (len(_baris(hasil)) > 1 and hasil.get("selisih_bermakna") is False
            and not re.search(r"belum\s+bermakna", jawaban.lower())):
        return "tidak menyebut selisih belum bermakna"
    for pola, jenis in ((_KATA_SEBAB, "sebab-akibat"), (_KATA_JANJI, "janji"),
                        (_KATA_MEMILIH, "memilih pengepul")):
        kata = _kata_terlarang(jawaban, fakta, pola)
        if kata:
            return f"kata {jenis}: {kata}"
    return None


# ---------------------------------------------------------------- panggil LLM

def _panggil_llm(prompt: str, cfg: dict) -> str:
    """Satu kali panggil Gemini tanpa retry. Melempar exception bila gagal."""
    from google import genai
    from google.genai import types

    batas_s = max(cfg["timeout_s"], 10)  # Gemini menolak batas waktu < 10 detik
    kunci = (cfg["api_key"], batas_s)
    if kunci not in _klien:
        _klien[kunci] = genai.Client(
            api_key=cfg["api_key"],
            http_options=types.HttpOptions(
                timeout=int(batas_s * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    resp = _klien[kunci].models.generate_content(
        model=cfg["model"],
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=INSTRUKSI,
            temperature=0.2,
            max_output_tokens=1024,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        ),
    )
    return (resp.text or "").strip()


def _kuota_habis(e: Exception) -> bool:
    kode = getattr(e, "code", None) or getattr(e, "status_code", None)
    return kode == 429 or "RESOURCE_EXHAUSTED" in str(e)


def _rapikan(teks: str) -> str:
    teks = re.sub(r"[*#_`]+", "", teks)
    return re.sub(r"\s+", " ", teks).strip()


def explain(hasil: dict) -> dict:
    """hasil = respons /v1/rank-pengepul (v0 atau v1). Selalu mengembalikan
    {"penjelasan": str, "sumber": "llm" | "template"} dan tidak pernah melempar error."""
    global _jeda_sampai
    if not isinstance(hasil, dict):
        hasil = {}
    try:
        cadangan = {"penjelasan": _template(hasil), "sumber": "template"}
    except Exception:  # pengaman terakhir: bentuk input sangat aneh
        log.exception("template gagal")
        return {"penjelasan": "Ini masih data simulasi. Penjelasan belum tersedia.",
                "sumber": "template"}

    cfg = _cfg()
    if not cfg["api_key"]:
        return cadangan
    if time.monotonic() < _jeda_sampai:
        log.info("genai: masih jeda setelah kuota habis, pakai template")
        return cadangan

    try:
        fut = _executor.submit(_panggil_llm, _prompt(hasil), cfg)
        jawaban = _rapikan(fut.result(timeout=cfg["timeout_s"] + 1))
    except FutureTimeout:
        log.warning("genai: timeout > %.1f s, pakai template", cfg["timeout_s"])
        return cadangan
    except Exception as e:  # jaringan, 4xx/5xx, SDK belum terpasang, dll.
        if _kuota_habis(e):
            _jeda_sampai = time.monotonic() + cfg["jeda_s"]
            log.warning("genai: kuota habis (429), jeda %.0f s", cfg["jeda_s"])
        else:
            log.warning("genai: gagal (%s), pakai template", type(e).__name__)
        return cadangan

    alasan = _cek_jawaban(jawaban, hasil)
    if alasan:
        log.warning("genai: jawaban ditolak (%s), pakai template", alasan)
        return cadangan
    return {"penjelasan": jawaban, "sumber": "llm"}
