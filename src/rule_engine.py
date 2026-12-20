"""Lapis 1: Basis Pengetahuan Aturan (Logika Proposisional & Forward Chaining)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from src.preprocessing import QUESTION_WORDS, clean_text, preprocess_text, tokenize

# Definisi kata kunci/frasa untuk proposisi atomik sesuai rancangan M2
DOMAIN_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "P_cuti": (
        "cuti",
        "henti",
        "tunda",
        "aktif kembali",
        "non aktif",
        "nonaktif",
    ),
    "P_krs": (
        "krs",
        "sks",
        "ips",
        "ipk",
        "prasyarat",
        "batal",
        "tambah",
        "beban studi",
        "rencana studi",
    ),
    "P_ta": (
        "skripsi",
        "tugas akhir",
        "sidang",
        "seminar",
        "proposal",
        "kp",
        "kerja praktik",
        "magang",
    ),
    "P_lulus": (
        "lulus",
        "yudisium",
        "wisuda",
        "predikat",
        "cumlaude",
        "transkrip",
    ),
}

# Pemetaan proposisi -> (Kode Aturan, Kode Kategori)
RULE_ROUTING: Dict[str, Tuple[str, str]] = {
    "P_cuti": ("R2", "K-01"),
    "P_krs": ("R3", "K-02"),
    "P_ta": ("R4", "K-03"),
    "P_lulus": ("R5", "K-04"),
}

# Urutan prioritas deterministik jika skor kecocokan antar-domain sama
RULE_PRIORITY = ("P_cuti", "P_ta", "P_krs", "P_lulus")


@dataclass
class RuleEngineResult:
    """Hasil inferensi Lapis 1 (Basis Pengetahuan Aturan)."""

    aturan_aktif: str
    kategori: Optional[str]
    aksi: str
    proposisi: Dict[str, bool]
    matched_terms: Dict[str, List[str]]
    meaningful_tokens: List[str]
    pesan_klarifikasi: Optional[str] = None


def _find_pattern_matches(
    cleaned_query: str, raw_tokens: Set[str], stemmed_tokens: Set[str], patterns: Tuple[str, ...]
) -> List[str]:
    """Mencari kecocokan token atau frasa domain pada kueri."""
    matches: List[str] = []
    for pat in patterns:
        if " " in pat:
            if re_contains_phrase(cleaned_query, pat):
                matches.append(pat)
        elif pat in raw_tokens or pat in stemmed_tokens:
            matches.append(pat)
    return matches


def re_contains_phrase(text: str, phrase: str) -> bool:
    """Memeriksa apakah frasa muncul sebagai batas kata utuh dalam teks."""
    padded_text = f" {text} "
    return f" {phrase} " in padded_text


def evaluate_rules(query: str) -> RuleEngineResult:
    """Menjalankan inferensi Forward Chaining (R1-R6) pada kueri pengguna.

    Aturan R7 (Adaptive Refusal) dievaluasi setelah tahap Lapis 2 (Document Retriever)
    berdasarkan ambang batas kemiripan kosinus tau.
    """
    cleaned = clean_text(query)
    raw_tokens = tokenize(query)
    meaningful_tokens = preprocess_text(query, use_stemming=True)

    raw_set = set(raw_tokens)
    stemmed_set = set(meaningful_tokens)

    has_question_or_formal = any(
        tok in QUESTION_WORDS or tok in stemmed_set for tok in raw_tokens
    )
    # P_ambigu: jumlah token bermakna <= 1 atau tidak ada kata tanya/objek formal
    p_ambigu = len(meaningful_tokens) <= 1 or not has_question_or_formal

    matched_terms: Dict[str, List[str]] = {}
    proposisi: Dict[str, bool] = {"P_ambigu": p_ambigu}

    for prop_name, patterns in DOMAIN_PATTERNS.items():
        hits = _find_pattern_matches(cleaned, raw_set, stemmed_set, patterns)
        matched_terms[prop_name] = hits
        proposisi[prop_name] = len(hits) > 0

    # R1 (Guardrail Klarifikasi): P_ambigu -> Aksi = MINTA_KLARIFIKASI
    if p_ambigu:
        return RuleEngineResult(
            aturan_aktif="R1",
            kategori=None,
            aksi="MINTA_KLARIFIKASI",
            proposisi=proposisi,
            matched_terms=matched_terms,
            meaningful_tokens=meaningful_tokens,
            pesan_klarifikasi=(
                "Mohon perjelas prosedur atau layanan akademik apa yang Anda maksud "
                "(misalnya: cuti akademik, beban SKS/KRS, kerja praktik, tugas akhir, atau kelulusan)."
            ),
        )

    # R2-R5 (Routing Domain): pilih domain dengan jumlah kecocokan terbanyak, tie-break via RULE_PRIORITY
    active_domains = [p for p in RULE_PRIORITY if proposisi[p]]
    if active_domains:
        best_prop = max(
            active_domains,
            key=lambda p: (len(matched_terms[p]), -RULE_PRIORITY.index(p)),
        )
        rule_id, category = RULE_ROUTING[best_prop]
        return RuleEngineResult(
            aturan_aktif=rule_id,
            kategori=category,
            aksi="RETRIEVE_TOP_K",
            proposisi=proposisi,
            matched_terms=matched_terms,
            meaningful_tokens=meaningful_tokens,
        )

    # R6 (Fallback Pencarian Global Korpus): ~P_ambigu ^ ~(P_cuti v P_krs v P_ta v P_lulus) -> K-ALL
    return RuleEngineResult(
        aturan_aktif="R6",
        kategori="K-ALL",
        aksi="RETRIEVE_TOP_K",
        proposisi=proposisi,
        matched_terms=matched_terms,
        meaningful_tokens=meaningful_tokens,
    )
