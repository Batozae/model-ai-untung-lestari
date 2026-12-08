import time

import pytest

from genai import explain as ex

# ---------------------------------------------------------------- data contoh

V0_TIDAK_BERMAKNA = {
    "ranking": [
        {"rank": 1, "pengepul": "Pengepul A", "n_nota": 29, "prediksi_rendemen": 0.673,
         "ci95_efek": [-0.01, 0.02]},
        {"rank": 2, "pengepul": "Pengepul B", "n_nota": 25, "prediksi_rendemen": 0.668,
         "ci95_efek": [-0.015, 0.01]},
        {"rank": 3, "pengepul": "Pengepul C", "n_nota": 19, "prediksi_rendemen": 0.661,
         "ci95_efek": [-0.02, 0.008]},
    ],
    "selisih_bermakna": False,
    "catatan": "Selisih antar pengepul belum jelas secara statistik.",
    "harga_beli_kg": 7000,
    "peringatan": None,
    "model_version": "v0",
    "data_basis": "sintetis",
}

V0_BERMAKNA = {**V0_TIDAK_BERMAKNA, "selisih_bermakna": True, "catatan": None}

V0_DI_LUAR_RENTANG = {
    **V0_TIDAK_BERMAKNA,
    "harga_beli_kg": 9500,
    "peringatan": "Harga di luar rentang data latih (Rp6400-Rp7550); "
                  "prediksi kurang bisa diandalkan.",
}

V1 = {
    "ranking": [
        {"rank": 1, "pengepul": "Pengepul A", "harga_beli_kg": 7000, "sumber_harga": "input",
         "prediksi_rendemen": 0.673, "biaya_per_kg_pk": 10401.2,
         "rentang_biaya": [10100, 10700]},
        {"rank": 2, "pengepul": "Pengepul B", "harga_beli_kg": 7200, "sumber_harga": "tipikal",
         "prediksi_rendemen": 0.68, "biaya_per_kg_pk": 10588.2,
         "rentang_biaya": [10300, 10900]},
    ],
    "selisih_bermakna": False,
    "catatan": None,
    "peringatan": None,
    "model_version": "v1",
    "data_basis": "sintetis",
}

KOSONG = {"ranking": [], "selisih_bermakna": False, "harga_beli_kg": 7000,
          "data_basis": "sintetis"}

JAWABAN_BAIK_V0 = (
    "Ini masih data simulasi, jadi angkanya hanya perkiraan. Urutan pertama dari sistem "
    "adalah Pengepul A dengan perkiraan rendemen 67,3% dari 29 nota, lalu Pengepul B "
    "66,8% dan Pengepul C 66,1%. Selisih antar pengepul belum bermakna, jadi urutan ini "
    "belum bisa jadi pegangan utama."
)


@pytest.fixture(autouse=True)
def bersih(monkeypatch):
    """Default: ada API key palsu, timeout singkat, tanpa jeda kuota."""
    monkeypatch.setenv("GENAI_API_KEY", "kunci-palsu-untuk-uji")
    monkeypatch.setenv("GENAI_TIMEOUT_S", "0.5")
    monkeypatch.setenv("GENAI_COOLDOWN_S", "60")
    monkeypatch.setattr(ex, "_jeda_sampai", 0.0)


def llm_menjawab(monkeypatch, teks):
    panggilan = []

    def palsu(prompt, cfg):
        panggilan.append(prompt)
        return teks

    monkeypatch.setattr(ex, "_panggil_llm", palsu)
    return panggilan


def llm_error(monkeypatch, err):
    def palsu(prompt, cfg):
        raise err

    monkeypatch.setattr(ex, "_panggil_llm", palsu)


def cek_format(out):
    assert set(out) == {"penjelasan", "sumber"}
    assert out["sumber"] in ("llm", "template")
    assert isinstance(out["penjelasan"], str) and out["penjelasan"]
    assert "simulasi" in out["penjelasan"].lower()


# ---------------------------------------------------------------- 1. tidak ada pengepul

def test_01_ranking_kosong(monkeypatch):
    monkeypatch.delenv("GENAI_API_KEY")
    out = ex.explain(KOSONG)
    cek_format(out)
    assert out["sumber"] == "template"
    assert "belum ada data pengepul" in out["penjelasan"].lower()


def test_02_field_ranking_hilang_dan_input_aneh(monkeypatch):
    monkeypatch.delenv("GENAI_API_KEY")
    for hasil in ({}, {"selisih_bermakna": False}, None, "bukan dict",
                  {"ranking": "rusak"}, {"ranking": [None, {"rank": 1}]}):
        out = ex.explain(hasil)
        cek_format(out)
        assert out["sumber"] == "template"


# ---------------------------------------------------------------- 2. ada pengepul

def test_03_ada_pengepul_selisih_tidak_bermakna_template(monkeypatch):
    monkeypatch.delenv("GENAI_API_KEY")
    out = ex.explain(V0_TIDAK_BERMAKNA)
    cek_format(out)
    p = out["penjelasan"]
    assert "Pengepul A" in p and "67,3%" in p
    assert "belum bermakna" in p


def test_04_ada_pengepul_selisih_bermakna_template(monkeypatch):
    monkeypatch.delenv("GENAI_API_KEY")
    out = ex.explain(V0_BERMAKNA)
    cek_format(out)
    assert "belum bermakna" not in out["penjelasan"]
    assert "sudah cukup jelas" in out["penjelasan"]


def test_05_harga_di_luar_rentang_peringatan_ikut(monkeypatch):
    monkeypatch.delenv("GENAI_API_KEY")
    out = ex.explain(V0_DI_LUAR_RENTANG)
    cek_format(out)
    assert "di luar rentang" in out["penjelasan"]


def test_06_format_v1_biaya_per_kg(monkeypatch):
    monkeypatch.delenv("GENAI_API_KEY")
    out = ex.explain(V1)
    cek_format(out)
    p = out["penjelasan"]
    assert "Rp10.401" in p and "biaya per kg padi pecah kulit" in p
    assert "harga tawaran yang diisi" in p


def test_07_field_per_pengepul_hilang(monkeypatch):
    monkeypatch.delenv("GENAI_API_KEY")
    hasil = {"ranking": [{"pengepul": "Pengepul A"}, {"pengepul": "Pengepul B"}]}
    out = ex.explain(hasil)
    cek_format(out)
    assert "Pengepul A" in out["penjelasan"]
    assert "belum bisa dijadikan pegangan" in out["penjelasan"]  # selisih_bermakna tidak ada


def test_08_template_sendiri_lolos_aturan():
    for hasil in (V0_TIDAK_BERMAKNA, V0_BERMAKNA, V0_DI_LUAR_RENTANG, V1, KOSONG):
        assert ex._cek_jawaban(ex._template(hasil), hasil) is None


# ---------------------------------------------------------------- 3. LLM berhasil

def test_09_llm_berhasil(monkeypatch):
    panggilan = llm_menjawab(monkeypatch, JAWABAN_BAIK_V0)
    out = ex.explain(V0_TIDAK_BERMAKNA)
    assert out == {"penjelasan": JAWABAN_BAIK_V0, "sumber": "llm"}
    fakta = panggilan[0]
    assert "SIMULASI" in fakta and "BELUM BERMAKNA" in fakta and "67,3%" in fakta


def test_10_markdown_dirapikan(monkeypatch):
    llm_menjawab(monkeypatch, "**" + JAWABAN_BAIK_V0 + "**\n")
    out = ex.explain(V0_TIDAK_BERMAKNA)
    assert out["sumber"] == "llm" and "*" not in out["penjelasan"]


# ---------------------------------------------------------------- 4. API gagal

def test_11_api_error(monkeypatch):
    llm_error(monkeypatch, ConnectionError("jaringan putus"))
    out = ex.explain(V0_TIDAK_BERMAKNA)
    cek_format(out)
    assert out["sumber"] == "template"


def test_12_api_lambat_timeout(monkeypatch):
    def lambat(prompt, cfg):
        time.sleep(3)
        return JAWABAN_BAIK_V0

    monkeypatch.setattr(ex, "_panggil_llm", lambat)
    mulai = time.monotonic()
    out = ex.explain(V0_TIDAK_BERMAKNA)
    assert out["sumber"] == "template"
    assert time.monotonic() - mulai < 2.5


def test_13_kuota_habis_lalu_jeda(monkeypatch):
    from google.genai import errors

    llm_error(monkeypatch, errors.ClientError(
        429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}))
    assert ex.explain(V0_TIDAK_BERMAKNA)["sumber"] == "template"
    # Selama jeda, LLM tidak dipanggil sama sekali
    panggilan = llm_menjawab(monkeypatch, JAWABAN_BAIK_V0)
    assert ex.explain(V0_TIDAK_BERMAKNA)["sumber"] == "template"
    assert panggilan == []


def test_14_api_key_kosong_tidak_memanggil(monkeypatch):
    monkeypatch.setenv("GENAI_API_KEY", "")
    panggilan = llm_menjawab(monkeypatch, JAWABAN_BAIK_V0)
    assert ex.explain(V0_TIDAK_BERMAKNA)["sumber"] == "template"
    assert panggilan == []


def test_15_jawaban_kosong(monkeypatch):
    llm_menjawab(monkeypatch, "")
    assert ex.explain(V0_TIDAK_BERMAKNA)["sumber"] == "template"


# ---------------------------------------------------------------- 5. LLM melanggar aturan

@pytest.mark.parametrize("jawaban, alasan", [
    (JAWABAN_BAIK_V0.replace("67,3%", "67,3%, selisih 0,5 poin dari B"), "angka baru"),
    (JAWABAN_BAIK_V0.replace("67,3%", "67%"), "angka dibulatkan"),
    (JAWABAN_BAIK_V0.replace("Ini masih data simulasi, jadi angkanya", "Angkanya"),
     "tanpa simulasi"),
    (JAWABAN_BAIK_V0.replace("Selisih antar pengepul belum bermakna",
                             "Selisih antar pengepul cukup kecil"), "tanpa belum bermakna"),
    (JAWABAN_BAIK_V0 + " Rendemen A tinggi karena gabahnya kering.", "sebab-akibat"),
    (JAWABAN_BAIK_V0 + " Hasilnya pasti bagus.", "janji"),
    (JAWABAN_BAIK_V0 + " Sebaiknya pilih Pengepul A.", "memilih pengepul"),
    (JAWABAN_BAIK_V0 * 6, "terlalu panjang"),
])
def test_16_jawaban_melanggar_ditolak(monkeypatch, jawaban, alasan):
    llm_menjawab(monkeypatch, jawaban)
    out = ex.explain(V0_TIDAK_BERMAKNA)
    assert out["sumber"] == "template", alasan
    
@pytest.mark.parametrize("jawaban", [
    JAWABAN_BAIK_V0[:-30],  # terpotong di tengah kata
    "Data simulasi. selisih BELUM BERMAKNA? Fact says sudah bermakna): Handled properly. Rule",
])
def test_17_jawaban_terpotong_atau_bocor_ditolak(monkeypatch, jawaban):
    llm_menjawab(monkeypatch, jawaban)
    assert ex.explain(V0_TIDAK_BERMAKNA)["sumber"] == "template"
