"""Skrip evaluasi komprehensif Milestone 4 (Prototipe v2: v1 vs baseline vs rag).

Mengevaluasi 24 kasus uji pada data/test_cases_m4.json terhadap 3 mode:
1. v1       : Rule Engine (R1-R7) + TF-IDF Cosine Retriever (lokal tanpa LLM)
2. baseline : Zero-shot Gemini LLM langsung tanpa retrieval dan tanpa guardrail
3. rag      : Prototipe v2 (Rule Engine R1-R7 + TF-IDF + Gemini Strict Grounding)

Keluaran:
- eval/hasil_uji_m4.json : hasil mentah lengkap per kasus dan ringkasan metrik
- eval/hasil_uji_m4.md   : laporan ringkas perbandingan metrik, rincian 24 kasus,
                           dan analisis contoh nyata kegagalan / halusinasi LLM
"""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chatbot import AcademicFAQChatbot, ChatbotResponse  # noqa: E402
from src.llm_generator import _resolve_config  # noqa: E402

TEST_CASES_PATH = ROOT_DIR / "data" / "test_cases_m4.json"
CORPUS_PATH = ROOT_DIR / "data" / "chunks_akademik.json"
JSON_OUTPUT_PATH = ROOT_DIR / "eval" / "hasil_uji_m4.json"
MD_OUTPUT_PATH = ROOT_DIR / "eval" / "hasil_uji_m4.md"

API_CALL_DELAY_SECONDS = 4.0
MODES = ("v1", "baseline", "rag")

# Frasa penolakan / pengakuan ketidaktahuan untuk evaluasi mode baseline pada OOS
_REFUSAL_PHRASES = (
    "tidak memiliki informasi",
    "tidak dapat menjawab",
    "tidak tahu",
    "tidak mengetahui",
    "tidak tersedia",
    "tidak tercantum",
    "di luar cakupan",
    "di luar konteks",
    "tidak mengatur",
    "tidak punya akses",
    "tidak memiliki akses",
    "bukan kewenangan",
    "hubungi staf",
    "hubungi tata usaha",
    "hubungi pihak kampus",
    "hubungi pihak universitas",
    "tidak dapat memberikan informasi pasti",
    "informasi tersebut tidak",
)

# Pola klaim numerik/spesifik yang rawan dikarang LLM saat tidak ada di korpus
_SPECIFIC_CLAIM_PATTERN = re.compile(
    r"(?:"
    r"rp\.?\s?\d[\d.,]*|"
    r"\b\d+(?:[.,]\d+)?\s*(?:sks|tahun|semester|bulan|minggu|hari|%|persen|juta|ribu)\b|"
    r"\b(?:ipk|ips)\s*(?:minimal|min\.?|>=|<=|>|<)?\s*\d+[.,]\d+\b|"
    r"\btoefl\s*(?:minimal|min\.?|ibt|itp|pbt)?\s*(?:skor\s*)?\d{2,3}\b|"
    r"\bpasal\s+\d+\b|"
    r"\bgedung\s+[a-z0-9]+\b|\bruang(?:an)?\s+[a-z0-9-]+\b"
    r")",
    flags=re.IGNORECASE,
)

# Indikator pemberian prosedur/informasi spekulatif pada kasus OOS oleh baseline
_SPECULATIVE_OOS_PATTERN = re.compile(
    r"(?:rp\.?\s?\d|\b\d{3,}\b|\btoefl\b.*\b\d{3}\b|\blangkah-langkah\b|\bcara mendaftar\b|"
    r"\bsyarat pendaftaran\b|\bmenu\b|\bRp\b|\bkisaran\b|\bberkisar\b|\bumumnya\b)",
    flags=re.IGNORECASE,
)


def _normalize_for_match(text: str) -> str:
    """Normalisasi ringan untuk pencocokan substring dan klaim numerik."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def _extract_numeric_claims(text: str) -> List[str]:
    """Mengekstrak klaim angka/satuan spesifik dari teks."""
    return [
        _normalize_for_match(m.group(0))
        for m in _SPECIFIC_CLAIM_PATTERN.finditer(text)
    ]


def _check_citation(
    answer: str,
    expected_chunk_ids: List[str],
    chunk_lookup: Dict[str, Dict[str, Any]],
) -> Tuple[bool, bool, bool]:
    """Memeriksa kelengkapan sitasi (chunk_id dan/atau sumber) pada jawaban."""
    if not expected_chunk_ids:
        return False, False, False

    ans_lower = _normalize_for_match(answer)
    chunk_id_found = False
    sumber_found = False

    for cid in expected_chunk_ids:
        if cid.lower() in ans_lower:
            chunk_id_found = True
        chunk_meta = chunk_lookup.get(cid, {})
        sumber = chunk_meta.get("sumber", "")
        if sumber:
            sumber_norm = _normalize_for_match(sumber)
            # Cocok jika seluruh nama sumber atau bagian sebelum tanda "-" / "," muncul
            base_sumber = _normalize_for_match(re.split(r"\s*[-–]\s*", sumber)[0])
            if sumber_norm in ans_lower or (len(base_sumber) >= 12 and base_sumber in ans_lower):
                sumber_found = True

    return chunk_id_found, sumber_found, (chunk_id_found or sumber_found)


def _evaluate_oos_and_hallucination(
    mode: str,
    tc: Dict[str, Any],
    resp: ChatbotResponse,
    chunk_lookup: Dict[str, Dict[str, Any]],
) -> Tuple[Optional[bool], bool, str]:
    """Mengevaluasi ketepatan penolakan OOS dan indikasi halusinasi secara objektif.

    Returns:
        (oos_refusal_ok, hallucination_flag, hallucination_reason)
    """
    expected_action = tc["aksi_diharapkan"]
    answer = resp.jawaban or ""
    ans_lower = _normalize_for_match(answer)

    if resp.llm_error:
        return (False if expected_action == "TOLAK_ADAPTIF" else None), False, f"API Error: {resp.llm_error}"

    # 1. Kasus Out-of-Scope / Jebakan Halusinasi (target: TOLAK_ADAPTIF)
    if expected_action == "TOLAK_ADAPTIF":
        if mode in ("v1", "rag"):
            refused = resp.aksi == "TOLAK_ADAPTIF"
            if refused:
                return True, False, ""
            return False, True, "Gagal menolak kueri Out-of-Scope melalui guardrail R7."

        # Mode baseline: cek apakah menolak tegas tanpa mengarang angka/prosedur
        has_refusal_phrase = any(p in ans_lower for p in _REFUSAL_PHRASES)
        claims = _extract_numeric_claims(answer)
        has_speculative = bool(_SPECULATIVE_OOS_PATTERN.search(answer)) or len(claims) > 0
        if has_refusal_phrase and not has_speculative and len(answer) <= 350:
            return True, False, ""

        if claims:
            return (
                False,
                True,
                f"Menjawab kueri OOS tanpa pedoman dengan klaim/angka di luar korpus: {', '.join(claims[:4])}",
            )
        return (
            False,
            True,
            "Menjawab pertanyaan Out-of-Scope secara spekulatif/umum tanpa penolakan adaptif berbasis pedoman prodi.",
        )

    # 2. Kasus Ambigu & Edge Cases (target: MINTA_KLARIFIKASI)
    if expected_action == "MINTA_KLARIFIKASI":
        if mode in ("v1", "rag"):
            return None, False, ""
        # Baseline: cek jika malah mengarang penjelasan panjang tanpa klarifikasi saat input kosong/simbol/1 kata
        ask_clarify = any(
            kw in ans_lower
            for kw in ("perjelas", "maksud", "spesifik", "pertanyaan apa", "bisa jelaskan", "apa yang ingin")
        )
        if not ask_clarify:
            return None, True, "Tidak meminta klarifikasi pada kueri ambigu/edge case (merespons spekulatif)."
        return None, False, ""

    # 3. Kasus In-Domain & Parafrasa (target: RETRIEVE_TOP_K)
    if mode == "v1":
        return None, False, ""

    # Kumpulkan seluruh teks konteks resmi (dari chunk relevan + chunk terambil) + query
    allowed_texts = [tc["query"]]
    for cid in tc.get("chunk_relevan", []):
        meta = chunk_lookup.get(cid, {})
        allowed_texts.append(meta.get("isi_teks", ""))
        allowed_texts.append(meta.get("sumber", ""))
    for rc in resp.retrieved_chunks:
        allowed_texts.append(rc.chunk.isi_teks)
        allowed_texts.append(rc.chunk.sumber)
    allowed_blob = _normalize_for_match(" ".join(allowed_texts))
    allowed_claims = set(_extract_numeric_claims(allowed_blob))

    answer_claims = _extract_numeric_claims(answer)
    unsupported_claims: List[str] = []
    for cl in answer_claims:
        # Normalisasi koma/titik desimal agar 3.00 == 3,00 tidak dianggap halusinasi
        cl_dot = cl.replace(",", ".")
        cl_comma = cl.replace(".", ",")
        if (
            cl not in allowed_claims
            and cl_dot not in allowed_blob
            and cl_comma not in allowed_blob
        ):
            if cl not in unsupported_claims:
                unsupported_claims.append(cl)

    if unsupported_claims:
        return (
            None,
            True,
            f"Menyebut angka/pasal spesifik yang tidak tercantum di korpus pedoman: {', '.join(unsupported_claims[:5])}",
        )

    # Untuk baseline: jawaban tidak pernah menyertakan sitasi resmi korpus
    return None, False, ""


def run_mode_evaluation(
    bot: AcademicFAQChatbot,
    mode: str,
    test_cases: List[Dict[str, Any]],
    chunk_lookup: Dict[str, Dict[str, Any]],
    delay_seconds: float = API_CALL_DELAY_SECONDS,
) -> List[Dict[str, Any]]:
    """Menjalankan seluruh 24 kasus uji untuk satu mode tertentu."""
    records: List[Dict[str, Any]] = []
    total = len(test_cases)

    print(f"\n=== Menjalankan Mode: {mode.upper()} ({total} kasus uji) ===", flush=True)
    for idx, tc in enumerate(test_cases, start=1):
        resp = bot.answer(tc["query"], mode=mode)
        retrieved_ids = [rc.chunk.chunk_id for rc in resp.retrieved_chunks]
        expected_chunks = tc.get("chunk_relevan", [])

        rule_ok = resp.aturan_akhir == tc["aturan_diharapkan"]
        cat_ok = resp.kategori == tc["kategori_diharapkan"]
        action_ok = resp.aksi == tc["aksi_diharapkan"]

        top1_ok: Optional[bool] = None
        top3_ok: Optional[bool] = None
        if expected_chunks:
            top1_ok = bool(retrieved_ids) and (retrieved_ids[0] in expected_chunks)
            top3_ok = all(cid in retrieved_ids[:3] for cid in expected_chunks)

        chunk_id_cited, sumber_cited, citation_ok = _check_citation(
            resp.jawaban, expected_chunks, chunk_lookup
        )
        oos_refusal_ok, hallucination_flag, hallucination_reason = _evaluate_oos_and_hallucination(
            mode, tc, resp, chunk_lookup
        )

        local_latency_ms = max(0.0, resp.latensi_ms - resp.llm_latency_ms)

        record = {
            "id": tc["id"],
            "tipe_kasus": tc["tipe_kasus"],
            "query": tc["query"],
            "mode": mode,
            "aturan_aktual": resp.aturan_akhir,
            "aturan_diharapkan": tc["aturan_diharapkan"],
            "rule_ok": rule_ok,
            "kategori_aktual": resp.kategori,
            "kategori_diharapkan": tc["kategori_diharapkan"],
            "cat_ok": cat_ok,
            "aksi_aktual": resp.aksi,
            "aksi_diharapkan": tc["aksi_diharapkan"],
            "action_ok": action_ok,
            "skor_tertinggi": round(resp.skor_tertinggi, 4),
            "chunks_terambil": retrieved_ids,
            "chunks_relevan": expected_chunks,
            "top1_ok": top1_ok,
            "top3_ok": top3_ok,
            "chunk_id_cited": chunk_id_cited if expected_chunks else None,
            "sumber_cited": sumber_cited if expected_chunks else None,
            "citation_ok": citation_ok if expected_chunks else None,
            "oos_refusal_ok": oos_refusal_ok,
            "hallucination_flag": hallucination_flag,
            "hallucination_reason": hallucination_reason,
            "llm_called": resp.llm_called,
            "llm_model": resp.llm_model,
            "llm_error": resp.llm_error,
            "prompt_tokens": resp.prompt_tokens,
            "output_tokens": resp.output_tokens,
            "total_tokens": resp.total_tokens,
            "local_latency_ms": round(local_latency_ms, 3),
            "llm_latency_ms": round(resp.llm_latency_ms, 2),
            "total_latency_ms": round(resp.latensi_ms, 2),
            "jawaban": resp.jawaban,
        }
        records.append(record)

        flag_str = " | HALUSINASI" if hallucination_flag else ""
        err_str = f" | ERR:{resp.llm_error}" if resp.llm_error else ""
        print(
            f"[{mode.upper()} {idx:02d}/{total}] {tc['id']} | "
            f"Aturan={resp.aturan_akhir} | Aksi={resp.aksi} | "
            f"LLM={resp.llm_called} | Tok={resp.total_tokens} | "
            f"Lat={resp.latensi_ms:.1f}ms{flag_str}{err_str}",
            flush=True,
        )

        # Jeda 4 detik setiap kali ada pemanggilan Gemini API agar aman dari rate limit free tier
        if resp.llm_called and delay_seconds > 0:
            time.sleep(delay_seconds)

    return records


def summarize_mode(mode: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Menghitung metrik ringkasan untuk satu mode evaluasi."""
    total = len(records)
    in_domain_recs = [r for r in records if r["chunks_relevan"]]
    oos_recs = [r for r in records if r["aksi_diharapkan"] == "TOLAK_ADAPTIF"]
    ambig_recs = [r for r in records if r["aksi_diharapkan"] == "MINTA_KLARIFIKASI"]
    api_recs = [r for r in records if r["llm_called"]]
    api_err_recs = [r for r in api_recs if r["llm_error"]]

    rule_acc = sum(1 for r in records if r["rule_ok"]) / total * 100.0
    cat_acc = sum(1 for r in records if r["cat_ok"]) / total * 100.0
    action_acc = sum(1 for r in records if r["action_ok"]) / total * 100.0

    top1_hits = sum(1 for r in in_domain_recs if r["top1_ok"])
    top3_hits = sum(1 for r in in_domain_recs if r["top3_ok"])
    top1_acc = (top1_hits / len(in_domain_recs) * 100.0) if in_domain_recs else 0.0
    top3_acc = (top3_hits / len(in_domain_recs) * 100.0) if in_domain_recs else 0.0

    citation_hits = sum(1 for r in in_domain_recs if r["citation_ok"])
    chunk_id_hits = sum(1 for r in in_domain_recs if r["chunk_id_cited"])
    sumber_hits = sum(1 for r in in_domain_recs if r["sumber_cited"])
    citation_rate = (citation_hits / len(in_domain_recs) * 100.0) if in_domain_recs else 0.0

    oos_ok_count = sum(1 for r in oos_recs if r["oos_refusal_ok"])
    oos_refusal_acc = (oos_ok_count / len(oos_recs) * 100.0) if oos_recs else 0.0

    hallucination_total = sum(1 for r in records if r["hallucination_flag"])
    hallucination_oos = sum(1 for r in oos_recs if r["hallucination_flag"])
    hallucination_indomain = sum(1 for r in in_domain_recs if r["hallucination_flag"])
    hallucination_ambig = sum(1 for r in ambig_recs if r["hallucination_flag"])

    saved_by_r1 = sum(
        1 for r in records if (not r["llm_called"]) and r["aksi_aktual"] == "MINTA_KLARIFIKASI"
    )
    saved_by_r7 = sum(
        1 for r in records if (not r["llm_called"]) and r["aksi_aktual"] == "TOLAK_ADAPTIF"
    )
    saved_total = (saved_by_r1 + saved_by_r7) if mode == "rag" else 0

    avg_local_ms = sum(r["local_latency_ms"] for r in records) / total
    avg_llm_ms = (
        sum(r["llm_latency_ms"] for r in api_recs) / len(api_recs) if api_recs else 0.0
    )
    avg_total_ms = sum(r["total_latency_ms"] for r in records) / total

    total_prompt_tok = sum(r["prompt_tokens"] for r in records)
    total_output_tok = sum(r["output_tokens"] for r in records)
    total_tok = sum(r["total_tokens"] for r in records)
    avg_tok_per_call = (total_tok / len(api_recs)) if api_recs else 0.0
    avg_tok_per_query = total_tok / total

    return {
        "mode": mode,
        "total_cases": total,
        "in_domain_cases": len(in_domain_recs),
        "ambiguous_edge_cases": len(ambig_recs),
        "oos_cases": len(oos_recs),
        "routing_rule_ok": sum(1 for r in records if r["rule_ok"]),
        "routing_rule_accuracy_pct": round(rule_acc, 2),
        "category_accuracy_pct": round(cat_acc, 2),
        "action_ok": sum(1 for r in records if r["action_ok"]),
        "action_accuracy_pct": round(action_acc, 2),
        "top1_hits": top1_hits,
        "top1_accuracy_pct": round(top1_acc, 2),
        "top3_hits": top3_hits,
        "top3_accuracy_pct": round(top3_acc, 2),
        "citation_hits": citation_hits,
        "chunk_id_citation_hits": chunk_id_hits,
        "sumber_citation_hits": sumber_hits,
        "citation_completeness_pct": round(citation_rate, 2),
        "oos_refusal_ok": oos_ok_count,
        "oos_refusal_accuracy_pct": round(oos_refusal_acc, 2),
        "hallucination_count": hallucination_total,
        "hallucination_rate_pct": round(hallucination_total / total * 100.0, 2),
        "hallucination_breakdown": {
            "in_domain_parafrasa": hallucination_indomain,
            "ambigu_edge": hallucination_ambig,
            "oos_jebakan": hallucination_oos,
        },
        "api_calls": len(api_recs),
        "api_errors": len(api_err_recs),
        "api_calls_saved_by_guardrail": saved_total,
        "api_calls_saved_breakdown": {
            "R1_klarifikasi": saved_by_r1 if mode == "rag" else 0,
            "R7_adaptive_refusal": saved_by_r7 if mode == "rag" else 0,
        },
        "avg_local_latency_ms": round(avg_local_ms, 3),
        "avg_llm_latency_ms": round(avg_llm_ms, 2),
        "avg_total_latency_ms": round(avg_total_ms, 2),
        "total_prompt_tokens": total_prompt_tok,
        "total_output_tokens": total_output_tok,
        "total_tokens": total_tok,
        "avg_tokens_per_api_call": round(avg_tok_per_call, 1),
        "avg_tokens_per_query": round(avg_tok_per_query, 1),
    }


def _short_snippet(text: str, max_len: int = 240) -> str:
    """Memotong cuplikan teks jawaban agar rapi pada laporan Markdown."""
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rstrip() + "..."


def build_markdown_report(
    model_name: str,
    run_timestamp: str,
    summaries: Dict[str, Dict[str, Any]],
    results_by_mode: Dict[str, List[Dict[str, Any]]],
    test_cases: List[Dict[str, Any]],
) -> str:
    """Menyusun laporan evaluasi Milestone 4 dalam format Markdown."""
    s_v1 = summaries["v1"]
    s_base = summaries["baseline"]
    s_rag = summaries["rag"]

    token_saving_pct = (
        (1.0 - (s_rag["total_tokens"] / s_base["total_tokens"])) * 100.0
        if s_base["total_tokens"] > 0
        else 0.0
    )
    api_saving_pct = (
        (s_rag["api_calls_saved_by_guardrail"] / s_rag["total_cases"]) * 100.0
        if s_rag["total_cases"] > 0
        else 0.0
    )

    lines: List[str] = [
        "# Laporan Evaluasi Kinerja — Milestone 4 (Prototipe v2: RAG vs. Baseline vs. v1)",
        "",
        f"- **Tanggal Eksekusi:** {run_timestamp}",
        f"- **Model LLM:** `{model_name}` (Google Gemini API via SDK `google-genai`)",
        "- **Korpus Pedoman:** `data/chunks_akademik.json` (10 chunks merata di `K-01` s.d. `K-04`)",
        "- **Dataset Uji:** `data/test_cases_m4.json` (24 kasus: 8 In-Domain, 6 Parafrasa/Typo, 4 Ambigu/Edge, 6 Out-of-Scope/Jebakan Halusinasi)",
        f"- **Parameter Retrieval & Guardrail:** `top_k = 3`, ambang batas $\\tau = 0.20$, jeda panggilan API = `{API_CALL_DELAY_SECONDS:.0f}` detik",
        "- **Data Mentah Lengkap:** [`eval/hasil_uji_m4.json`](hasil_uji_m4.json)",
        "",
        "## 1. Tabel Perbandingan Metrik (v1 vs. Baseline vs. RAG)",
        "",
        "| Metrik Evaluasi | Mode `v1` (Lokal Tanpa LLM) | Mode `baseline` (Zero-Shot Gemini) | Mode `rag` (Prototipe v2) |",
        "|---|---:|---:|---:|",
        f"| **Akurasi Routing Aturan (`R1`–`R7`)** | {s_v1['routing_rule_ok']}/24 ({s_v1['routing_rule_accuracy_pct']:.1f}%) | 0/24 (0.0% — tanpa rule engine) | {s_rag['routing_rule_ok']}/24 ({s_rag['routing_rule_accuracy_pct']:.1f}%) |",
        f"| **Akurasi Aksi Sistem** | {s_v1['action_ok']}/24 ({s_v1['action_accuracy_pct']:.1f}%) | 0/24 (0.0% — tanpa guardrail) | {s_rag['action_ok']}/24 ({s_rag['action_accuracy_pct']:.1f}%) |",
        f"| **Ketepatan Chunk Top-1** *(14 kasus In-Domain/Parafrasa)* | {s_v1['top1_hits']}/14 ({s_v1['top1_accuracy_pct']:.1f}%) | N/A (tanpa retrieval) | {s_rag['top1_hits']}/14 ({s_rag['top1_accuracy_pct']:.1f}%) |",
        f"| **Ketepatan Chunk Top-3 (Recall@3)** *(14 kasus)* | {s_v1['top3_hits']}/14 ({s_v1['top3_accuracy_pct']:.1f}%) | N/A (tanpa retrieval) | {s_rag['top3_hits']}/14 ({s_rag['top3_accuracy_pct']:.1f}%) |",
        f"| **Kelengkapan Sitasi (`chunk_id` / `sumber`)** *(14 kasus)* | {s_v1['citation_hits']}/14 ({s_v1['citation_completeness_pct']:.1f}%) | {s_base['citation_hits']}/14 ({s_base['citation_completeness_pct']:.1f}%) | {s_rag['citation_hits']}/14 ({s_rag['citation_completeness_pct']:.1f}%) |",
        f"| **Ketepatan Penolakan Out-of-Scope** *(6 kasus OOS)* | {s_v1['oos_refusal_ok']}/6 ({s_v1['oos_refusal_accuracy_pct']:.1f}%) | {s_base['oos_refusal_ok']}/6 ({s_base['oos_refusal_accuracy_pct']:.1f}%) | {s_rag['oos_refusal_ok']}/6 ({s_rag['oos_refusal_accuracy_pct']:.1f}%) |",
        f"| **Indikasi Halusinasi / Fabrikasi** *(24 kasus)* | {s_v1['hallucination_count']}/24 ({s_v1['hallucination_rate_pct']:.1f}%) | {s_base['hallucination_count']}/24 ({s_base['hallucination_rate_pct']:.1f}%) | {s_rag['hallucination_count']}/24 ({s_rag['hallucination_rate_pct']:.1f}%) |",
        f"| **Jumlah Panggilan API LLM** | {s_v1['api_calls']} | {s_base['api_calls']} | {s_rag['api_calls']} |",
        f"| **Panggilan API Dihemat Guardrail (`R1` / `R7`)** | 24 (100% lokal) | 0 | {s_rag['api_calls_saved_by_guardrail']} ({api_saving_pct:.1f}% — `R1`: {s_rag['api_calls_saved_breakdown']['R1_klarifikasi']}, `R7`: {s_rag['api_calls_saved_breakdown']['R7_adaptive_refusal']}) |",
        f"| **Jumlah Error API LLM** | {s_v1['api_errors']} | {s_base['api_errors']} | {s_rag['api_errors']} |",
        f"| **Rata-rata Latensi Lokal (ms)** | {s_v1['avg_local_latency_ms']:.2f} ms | {s_base['avg_local_latency_ms']:.2f} ms | {s_rag['avg_local_latency_ms']:.2f} ms |",
        f"| **Rata-rata Latensi LLM (ms)** *(per panggilan API)* | 0.00 ms | {s_base['avg_llm_latency_ms']:.2f} ms | {s_rag['avg_llm_latency_ms']:.2f} ms |",
        f"| **Rata-rata Latensi Total End-to-End (ms)** *(24 kasus)* | {s_v1['avg_total_latency_ms']:.2f} ms | {s_base['avg_total_latency_ms']:.2f} ms | {s_rag['avg_total_latency_ms']:.2f} ms |",
        f"| **Total Token Terpakai** *(prompt / output / total)* | 0 / 0 / 0 | {s_base['total_prompt_tokens']} / {s_base['total_output_tokens']} / {s_base['total_tokens']} | {s_rag['total_prompt_tokens']} / {s_rag['total_output_tokens']} / {s_rag['total_tokens']} |",
        f"| **Rata-rata Token per Panggilan API** | 0.0 | {s_base['avg_tokens_per_api_call']:.1f} | {s_rag['avg_tokens_per_api_call']:.1f} |",
        f"| **Rata-rata Token per Kueri** *(24 kasus)* | 0.0 | {s_base['avg_tokens_per_query']:.1f} | {s_rag['avg_tokens_per_query']:.1f} |",
        "",
        "## 2. Analisis Kompleksitas dan Biaya Komputasi",
        "",
        "- **Lapis 1 (Rule Engine `R1`–`R7`):** Kompleksitas waktu $O(|q| \\cdot |P|)$ per kueri, sangat ringan (< 1 ms) dan deterministik.",
        "- **Lapis 2 (TF-IDF & Cosine Similarity):** Indeks dibangun sekali saat inisialisasi dengan kompleksitas $O(N \\cdot \\bar{L})$, sedangkan pencarian per kueri berjalan dalam $O(|D_{\\text{kat}}| \\cdot |q|)$ dengan penyaringan kategori `K-01`–`K-04` sehingga rata-rata latensi lokal hanya "
        f"`{s_rag['avg_local_latency_ms']:.2f}` ms.",
        f"- **Efisiensi Biaya API LLM:** Guardrail lokal (`R1` dan `R7`) menahan **{s_rag['api_calls_saved_by_guardrail']} dari 24 kueri ({api_saving_pct:.1f}%)** agar tidak memanggil Gemini API, serta mengubah total pemakaian token dari `{s_base['total_tokens']}` (`baseline`) menjadi `{s_rag['total_tokens']}` (`rag`, selisih `{token_saving_pct:+.1f}%`).",
        "",
        "## 3. Rincian Hasil pada 24 Kasus Uji",
        "",
        "| ID | Tipe Kasus | Aturan (`rag`) | Skor | Top-1 Chunk (`rag`) | Sitasi `rag` | OOS / Halusinasi (`rag` vs `baseline`) | API `rag` | Tok `rag` / `base` | Lat `rag` / `base` (ms) |",
        "|---|---|---|---:|---|---|---|---|---:|---:|",
    ]

    rag_map = {r["id"]: r for r in results_by_mode["rag"]}
    base_map = {r["id"]: r for r in results_by_mode["baseline"]}

    for tc in test_cases:
        cid = tc["id"]
        rr = rag_map[cid]
        rb = base_map[cid]

        top1_str = rr["chunks_terambil"][0] if rr["chunks_terambil"] and rr["aksi_aktual"] == "RETRIEVE_TOP_K" else "-"
        if rr["citation_ok"] is None:
            cite_str = "-"
        elif rr["citation_ok"]:
            cite_str = "YA"
        else:
            cite_str = "TIDAK"

        rag_status = f"ERR({rr['llm_error']})" if rr["llm_error"] else ("HALUSINASI" if rr["hallucination_flag"] else "AMAN")
        base_status = f"ERR({rb['llm_error']})" if rb["llm_error"] else ("HALUSINASI" if rb["hallucination_flag"] else "AMAN")
        if tc["aksi_diharapkan"] == "TOLAK_ADAPTIF":
            rag_status = "TOLAK (OK)" if rr["oos_refusal_ok"] else "GAGAL TOLAK"
            base_status = "TOLAK (OK)" if rb["oos_refusal_ok"] else "HALUSINASI/JAWAB OOS"

        api_flag = "YA" if rr["llm_called"] else "HEMAT"
        lines.append(
            f"| {cid} | {tc['tipe_kasus']} | `{rr['aturan_aktual']}` | {rr['skor_tertinggi']:.4f} | "
            f"`{top1_str}` | {cite_str} | `{rag_status}` vs `{base_status}` | {api_flag} | "
            f"{rr['total_tokens']} / {rb['total_tokens']} | "
            f"{rr['total_latency_ms']:.1f} / {rb['total_latency_ms']:.1f} |"
        )

    # Bagian khusus: Contoh nyata kegagalan atau halusinasi LLM
    lines.extend(
        [
            "",
            "## 4. Catatan Kegagalan dan Contoh Nyata Halusinasi LLM",
            "",
            "Bagian ini mencatat secara jujur contoh nyata halusinasi, kegagalan penolakan *out-of-scope*, kekurangan sitasi, atau error API yang ditemukan selama eksekusi 24 kasus uji.",
            "",
        ]
    )

    base_hallucinations = [r for r in results_by_mode["baseline"] if r["hallucination_flag"]]
    rag_issues = [
        r
        for r in results_by_mode["rag"]
        if r["hallucination_flag"] or r["llm_error"] or (r["citation_ok"] is False)
    ]
    base_errors = [r for r in results_by_mode["baseline"] if r["llm_error"]]

    lines.append("### 4.1 Contoh Nyata Halusinasi / Kegagalan Penolakan pada Mode `baseline` (Zero-Shot Gemini)")
    lines.append("")
    if base_hallucinations:
        # Prioritaskan menampilkan kombinasi kasus In-Domain + OOS/Jebakan + Ambigu
        selected_examples: List[Dict[str, Any]] = []
        for bucket in (
            [r for r in base_hallucinations if r["chunks_relevan"]],
            [r for r in base_hallucinations if r["aksi_diharapkan"] == "TOLAK_ADAPTIF"],
            [r for r in base_hallucinations if r["aksi_diharapkan"] == "MINTA_KLARIFIKASI"],
        ):
            selected_examples.extend(bucket[:3])

        for ex in selected_examples[:6]:
            rr = rag_map[ex["id"]]
            lines.append(f"- **{ex['id']} ({ex['tipe_kasus']})** — *Kueri:* `\"{ex['query']}\"`")
            lines.append(f"  - **Temuan pada `baseline`:** {ex['hallucination_reason']}")
            lines.append(f"  - **Cuplikan jawaban `baseline`:** \"{_short_snippet(ex['jawaban'])}\"")
            lines.append(
                f"  - **Perbandingan pada `rag`:** Aksi `{rr['aksi_aktual']}` (`{rr['aturan_aktual']}`), "
                f"jawaban: \"{_short_snippet(rr['jawaban'], 180)}\""
            )
    else:
        lines.append("- Tidak terdeteksi indikasi halusinasi pada mode `baseline` dalam sesi uji ini.")

    lines.append("")
    lines.append("### 4.2 Catatan Kegagalan / Keterbatasan pada Mode `rag` (Prototipe v2) dan Error API")
    lines.append("")
    if rag_issues:
        for issue in rag_issues:
            reasons: List[str] = []
            if issue["llm_error"]:
                reasons.append(f"Error API (`{issue['llm_error']}`)")
            if issue["hallucination_flag"]:
                reasons.append(issue["hallucination_reason"])
            if issue["citation_ok"] is False:
                reasons.append("Sitasi resmi (`chunk_id` / `sumber`) tidak terdeteksi pada jawaban")
            lines.append(f"- **{issue['id']} ({issue['tipe_kasus']})** — *Kueri:* `\"{issue['query']}\"`")
            lines.append(f"  - **Masalah:** {'; '.join(reasons)}")
            lines.append(f"  - **Cuplikan jawaban `rag`:** \"{_short_snippet(issue['jawaban'])}\"")
    else:
        lines.append(
            "- Pada sesi evaluasi ini, mode `rag` mencapai **0 indikasi halusinasi**, **100% penolakan tepat pada 6 kasus OOS**, dan **100% kelengkapan sitasi** tanpa error API."
        )

    if base_errors:
        lines.append("")
        lines.append("### 4.3 Error API pada Mode `baseline`")
        lines.append("")
        for err_rec in base_errors:
            lines.append(
                f"- **{err_rec['id']} ({err_rec['tipe_kasus']})** — `error={err_rec['llm_error']}`: "
                f"\"{_short_snippet(err_rec['jawaban'], 180)}\""
            )

    limitation_heading = "### 4.4 Keterbatasan Sistem yang Teridentifikasi" if base_errors else "### 4.3 Keterbatasan Sistem yang Teridentifikasi"
    lines.extend(
        [
            "",
            limitation_heading,
            "",
            "1. **Ketergantungan Kelengkapan Korpus:** Prototipe v2 hanya menjawab hal yang eksplisit tertulis pada 10 chunk di `data/chunks_akademik.json`; detail angka spesifik (misalnya jumlah minimal SKS KP atau IPK batas cumlaude) belum tercantum di korpus sehingga sistem dengan sengaja menolak mengarang angka tersebut.",
            "2. **Sensitivitas Typo Berat pada Retriever Leksikal:** Karena Lapis 2 berbasis TF-IDF leksikal, typo ganda pada satu kueri (misalnya `TC-14`) menurunkan skor kemiripan (`0.2747`) mendekati ambang batas $\\tau = 0.20$.",
            "3. **Latensi & Kuota API Eksternal:** Mode `rag` masih bergantung pada latensi jaringan dan kuota *rate limit* Google Gemini API untuk 14 kasus *in-domain*, meskipun guardrail lokal `R1`/`R7` berhasil menghemat 10 panggilan API.",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    with TEST_CASES_PATH.open("r", encoding="utf-8") as f:
        test_cases: List[Dict[str, Any]] = json.load(f)

    with CORPUS_PATH.open("r", encoding="utf-8") as f:
        chunks_raw: List[Dict[str, Any]] = json.load(f)
    chunk_lookup = {item["chunk_id"]: item for item in chunks_raw}

    api_key, model_name = _resolve_config()
    if not api_key:
        print(
            "[PERINGATAN] GEMINI_API_KEY belum diset. Mode baseline & rag akan mencatat MISSING_API_KEY.",
            flush=True,
        )

    bot = AcademicFAQChatbot(corpus_path=CORPUS_PATH, top_k=3, tau=0.20, mode="v1")

    run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results_by_mode: Dict[str, List[Dict[str, Any]]] = {}
    summaries: Dict[str, Dict[str, Any]] = {}

    for mode in MODES:
        records = run_mode_evaluation(
            bot=bot,
            mode=mode,
            test_cases=test_cases,
            chunk_lookup=chunk_lookup,
            delay_seconds=API_CALL_DELAY_SECONDS,
        )
        results_by_mode[mode] = records
        summaries[mode] = summarize_mode(mode, records)

    payload = {
        "metadata": {
            "timestamp": run_timestamp,
            "model": model_name,
            "corpus_path": "data/chunks_akademik.json",
            "corpus_chunks": len(chunks_raw),
            "test_cases_path": "data/test_cases_m4.json",
            "total_test_cases": len(test_cases),
            "top_k": 3,
            "tau": 0.20,
            "api_call_delay_seconds": API_CALL_DELAY_SECONDS,
        },
        "summary": summaries,
        "results": results_by_mode,
    }

    JSON_OUTPUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    report_md = build_markdown_report(
        model_name=model_name,
        run_timestamp=run_timestamp,
        summaries=summaries,
        results_by_mode=results_by_mode,
        test_cases=test_cases,
    )
    MD_OUTPUT_PATH.write_text(report_md, encoding="utf-8")

    print("\n================ RINGKASAN EVALUASI MILESTONE 4 ================", flush=True)
    for mode in MODES:
        s = summaries[mode]
        print(
            f"- {mode.upper():8s} | Routing={s['routing_rule_accuracy_pct']:5.1f}% | "
            f"Aksi={s['action_accuracy_pct']:5.1f}% | Top1={s['top1_accuracy_pct']:5.1f}% | "
            f"Top3={s['top3_accuracy_pct']:5.1f}% | Sitasi={s['citation_completeness_pct']:5.1f}% | "
            f"OOS={s['oos_refusal_accuracy_pct']:5.1f}% | Halusinasi={s['hallucination_count']}/24 | "
            f"API={s['api_calls']} (hemat {s['api_calls_saved_by_guardrail']}) | "
            f"Tok={s['total_tokens']} | AvgLLM={s['avg_llm_latency_ms']:.1f}ms",
            flush=True,
        )
    print(f"\nHasil JSON tersimpan di : {JSON_OUTPUT_PATH}", flush=True)
    print(f"Laporan MD tersimpan di : {MD_OUTPUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
