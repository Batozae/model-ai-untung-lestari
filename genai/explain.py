"""Saat ini hanya fallback berbasis template. Tambahkan pemanggilan API LLM di explain();
jika API gagal/lambat/kuota habis, kembalikan _template() (sumber = "template")."""


def _template(h: dict) -> str:
    rank = h.get("ranking", [])
    teks = [
        "Catatan: perkiraan ini berbasis data historis yang masih sedikit (indikatif), "
        "bukan jaminan hasil."
    ]
    if rank:
        atas = rank[0]
        teks.append(
            f"Pengepul dengan perkiraan rendemen tertinggi saat ini adalah {atas['pengepul']} "
            f"({atas['prediksi_rendemen'] * 100:.1f}%)."
        )
    if h.get("selisih_bermakna") is False:
        teks.append("Selisih antar pengepul masih kecil dan belum bermakna secara statistik, "
                    "jadi jangan dijadikan dasar utama memilih pengepul.")
    if h.get("harga_beli_kg"):
        teks.append("Harga beli per kg adalah faktor yang paling konsisten terkait rendemen.")
    return " ".join(teks)


def explain(hasil: dict) -> dict:
    # TODO (Afifah): coba panggil API LLM di sini; pada error/timeout/kuota habis -> template.
    return {"penjelasan": _template(hasil), "sumber": "template"}