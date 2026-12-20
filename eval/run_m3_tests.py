"""Skrip pengujian otomatis Prototipe v1 (Milestone 3) pada test_cases_m2.json dan kasus batas."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chatbot import AcademicFAQChatbot  # noqa: E402

TEST_CASES_PATH = ROOT_DIR / "data" / "test_cases_m2.json"
REPORT_PATH = ROOT_DIR / "eval" / "hasil_uji_m3.md"

# Kasus batas tambahan untuk menguji ketahanan guardrail dan prapemrosesan (K3)
EDGE_CASES: List[Dict[str, Any]] = [
    {
        "id": "EDGE-01",
        "tipe_kasus": "Batas (String Kosong)",
        "query": "",
        "aturan_diharapkan": "R1",
        "kategori_diharapkan": None,
        "chunk_relevan": [],
        "aksi_diharapkan": "MINTA_KLARIFIKASI",
    },
    {
        "id": "EDGE-02",
        "tipe_kasus": "Batas (Simbol Saja)",
        "query": "??? !!!",
        "aturan_diharapkan": "R1",
        "kategori_diharapkan": None,
        "chunk_relevan": [],
        "aksi_diharapkan": "MINTA_KLARIFIKASI",
    },
    {
        "id": "EDGE-03",
        "tipe_kasus": "Batas (1 Kata Domain)",
        "query": "cuti",
        "aturan_diharapkan": "R1",
        "kategori_diharapkan": None,
        "chunk_relevan": [],
        "aksi_diharapkan": "MINTA_KLARIFIKASI",
    },
]


def evaluate_suite(bot: AcademicFAQChatbot, cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Menjalankan seluruh kasus uji dan mencatat status berhasil/gagal per kasus."""
    results: List[Dict[str, Any]] = []

    for tc in cases:
        resp = bot.answer(tc["query"])
        retrieved_ids = [rc.chunk.chunk_id for rc in resp.retrieved_chunks]
        expected_chunks = tc.get("chunk_relevan", [])

        rule_ok = resp.aturan_akhir == tc["aturan_diharapkan"]
        cat_ok = resp.kategori == tc["kategori_diharapkan"]
        action_ok = resp.aksi == tc["aksi_diharapkan"]
        if expected_chunks:
            chunk_ok = all(cid in retrieved_ids for cid in expected_chunks)
        else:
            chunk_ok = True

        passed = rule_ok and cat_ok and action_ok and chunk_ok
        results.append(
            {
                "id": tc["id"],
                "tipe_kasus": tc["tipe_kasus"],
                "query": tc["query"],
                "aturan_aktual": resp.aturan_akhir,
                "aturan_diharapkan": tc["aturan_diharapkan"],
                "kategori_aktual": resp.kategori,
                "kategori_diharapkan": tc["kategori_diharapkan"],
                "aksi_aktual": resp.aksi,
                "aksi_diharapkan": tc["aksi_diharapkan"],
                "skor_maks": resp.skor_tertinggi,
                "chunks_aktual": retrieved_ids,
                "chunks_diharapkan": expected_chunks,
                "latensi_ms": resp.latensi_ms,
                "status": "BERHASIL" if passed else "GAGAL",
            }
        )
    return results


def build_markdown_report(
    m2_results: List[Dict[str, Any]], edge_results: List[Dict[str, Any]]
) -> str:
    """Menyusun laporan singkat hasil uji awal Milestone 3 dalam format Markdown."""
    all_results = m2_results + edge_results
    total_m2 = len(m2_results)
    passed_m2 = sum(1 for r in m2_results if r["status"] == "BERHASIL")
    total_all = len(all_results)
    passed_all = sum(1 for r in all_results if r["status"] == "BERHASIL")
    avg_latency = sum(r["latensi_ms"] for r in all_results) / total_all if total_all else 0.0

    lines = [
        "# Laporan Singkat Hasil Uji Awal — Milestone 3 (Prototipe v1)",
        "",
        "- **Peran Penguji:** Rizqy Hergiansyah (Algorithm Engineer — Rule Engine & Document Retrieval)",
        "- **Komponen yang Diuji:** Prapemrosesan Teks + Lapis 1 (Basis Aturan `R1`–`R6`) + Lapis 2 (TF-IDF & Cosine Similarity + `R7`, $k=3$, $\\tau=0.20$)",
        f"- **Hasil Kasus Uji M2 (`data/test_cases_m2.json`):** {passed_m2}/{total_m2} BERHASIL ({(passed_m2 / total_m2 * 100):.1f}%)",
        f"- **Hasil Total (+ Kasus Batas):** {passed_all}/{total_all} BERHASIL ({(passed_all / total_all * 100):.1f}%)",
        f"- **Rata-rata Latensi:** {avg_latency:.2f} ms (target M2: <= 1500 ms)",
        "",
        "## Rincian Hasil per Kasus Uji",
        "",
        "| ID | Tipe Kasus | Aturan (Aktual / Target) | Kategori (Aktual / Target) | Aksi (Aktual / Target) | Skor Maks | Latensi (ms) | Status |",
        "|---|---|---|---|---|---:|---:|---|",
    ]

    for r in all_results:
        cat_act = r["kategori_aktual"] if r["kategori_aktual"] is not None else "null"
        cat_exp = r["kategori_diharapkan"] if r["kategori_diharapkan"] is not None else "null"
        lines.append(
            f"| {r['id']} | {r['tipe_kasus']} | {r['aturan_aktual']} / {r['aturan_diharapkan']} | "
            f"{cat_act} / {cat_exp} | {r['aksi_aktual']} / {r['aksi_diharapkan']} | "
            f"{r['skor_maks']:.4f} | {r['latensi_ms']:.2f} | **{r['status']}** |"
        )

    lines.extend(
        [
            "",
            "## Rencana Peran Komponen LLM (Menuju Milestone 4)",
            "",
            "1. **Sintesis Jawaban Terkendali:** Pada Prototipe v2 (M4), potongan pasal *top-k* yang lolos Lapis 1 (`R1`–`R6`) dan ambang batas Lapis 2 (`skor >= 0,20`) akan diteruskan ke LLM menggunakan *System Prompt* anti-halusinasi.",
            "2. **Guardrail Lokal Tetap Prioritas:** Kueri ambigu (`R1`) dan kueri di luar cakupan (`R7`) tetap ditangani secara deterministik di lokal tanpa memanggil API LLM.",
            "3. **Sitasi Wajib:** LLM hanya bertugas menyusun penjelasan bahasa alami yang ramah mahasiswa berdasarkan konteks pasal yang diberikan beserta sitasi resmi.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    with TEST_CASES_PATH.open("r", encoding="utf-8") as f:
        m2_cases = json.load(f)

    bot = AcademicFAQChatbot(top_k=3, tau=0.20)
    m2_results = evaluate_suite(bot, m2_cases)
    edge_results = evaluate_suite(bot, EDGE_CASES)
    all_results = m2_results + edge_results

    print("=== HASIL UJI PROTOTIPE v1 (MILESTONE 3) ===")
    for r in all_results:
        print(
            f"[{r['status']}] {r['id']} ({r['tipe_kasus']}) | "
            f"Aturan: {r['aturan_aktual']} (target {r['aturan_diharapkan']}) | "
            f"Aksi: {r['aksi_aktual']} | Skor: {r['skor_maks']:.4f} | "
            f"Chunks: {r['chunks_aktual']} | {r['latensi_ms']:.2f} ms"
        )

    passed_all = sum(1 for r in all_results if r["status"] == "BERHASIL")
    total_all = len(all_results)
    print(f"\nRingkasan: {passed_all}/{total_all} kasus uji BERHASIL.")

    report_md = build_markdown_report(m2_results, edge_results)
    REPORT_PATH.write_text(report_md, encoding="utf-8")
    print(f"Laporan tersimpan di: {REPORT_PATH}")

    return 0 if passed_all == total_all else 1


if __name__ == "__main__":
    sys.exit(main())
