"""Lapis 1 & Guardrail: Basis Pengetahuan Aturan Logika Proposisional (R1-R7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from src.preprocessing import QUESTION_WORDS, clean_text, preprocess_text, tokenize

DEFAULT_TAU: float = 0.20

# Kata kunci / frasa proposisi atomik sesuai rancangan M2 dan data/chunks_akademik.json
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

# Prioritas tie-breaking deterministik jika jumlah kecocokan antar-domain sama
RULE_PRIORITY: Tuple[str, ...] = ("P_cuti", "P_ta", "P_krs", "P_lulus")


@dataclass
class RuleEngineResult:
    """Hasil inferensi aturan Lapis 1 (R1-R6)."""

    aturan_aktif: str
    kategori: Optional[str]
    aksi: str
    proposisi: Dict[str, bool]
    matched_terms: Dict[str, List[str]]
    meaningful_tokens: List[str]
    pesan_klarifikasi: Optional[str] = None


@dataclass
class GuardrailResult:
    """Hasil evaluasi guardrail Lapis 2 (Aturan R7 - Adaptive Refusal)."""

    aturan_akhir: str
    aksi: str
    lolos_ambang: bool
    pesan_penolakan: Optional[str] = None


def _contains_phrase(cleaned_text: str, phrase: str) -> bool:
    """Memeriksa apakah frasa muncul pada batas kata utuh dalam teks bersih."""
    return f" {phrase} " in f" {cleaned_text} "


def _find_pattern_matches(
    cleaned_query: str,
    raw_tokens: Set[str],
    stemmed_tokens: Set[str],
    patterns: Tuple[str, ...],
) -> List[str]:
    """Mencari kecocokan token atau frasa domain pada kueri."""
    matches: List[str] = []
    for pat in patterns:
        if " " in pat:
            if _contains_phrase(cleaned_query, pat):
                matches.append(pat)
        elif pat in raw_tokens or pat in stemmed_tokens:
            matches.append(pat)
    return matches


def evaluate_rules(query: str) -> RuleEngineResult:
    """Menjalankan inferensi Forward Chaining (R1-R6) pada kueri pengguna.

    - R1: P_ambigu -> Aksi = MINTA_KLARIFIKASI
    - R2: ~P_ambigu ^ P_cuti  -> Kategori = K-01
    - R3: ~P_ambigu ^ P_krs   -> Kategori = K-02
    - R4: ~P_ambigu ^ P_ta    -> Kategori = K-03
    - R5: ~P_ambigu ^ P_lulus -> Kategori = K-04
    - R6: ~P_ambigu ^ ~(P_cuti v P_krs v P_ta v P_lulus) -> Kategori = K-ALL
    """
    cleaned = clean_text(query)
    raw_tokens = tokenize(query)
    meaningful_tokens = preprocess_text(query, use_stemming=True)

    raw_set = set(raw_tokens)
    stemmed_set = set(meaningful_tokens)

    has_question_or_formal = any(
        tok in QUESTION_WORDS or tok in stemmed_set for tok in raw_tokens
    )
    p_ambigu = len(meaningful_tokens) <= 1 or not has_question_or_formal

    matched_terms: Dict[str, List[str]] = {}
    proposisi: Dict[str, bool] = {"P_ambigu": p_ambigu}

    for prop_name, patterns in DOMAIN_PATTERNS.items():
        hits = _find_pattern_matches(cleaned, raw_set, stemmed_set, patterns)
        matched_terms[prop_name] = hits
        proposisi[prop_name] = len(hits) > 0

    # R1 (Guardrail Klarifikasi)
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

    # R2-R5 (Routing Domain)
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

    # R6 (Fallback Pencarian Global Korpus -> K-ALL)
    return RuleEngineResult(
        aturan_aktif="R6",
        kategori="K-ALL",
        aksi="RETRIEVE_TOP_K",
        proposisi=proposisi,
        matched_terms=matched_terms,
        meaningful_tokens=meaningful_tokens,
    )


def evaluate_r7_guardrail(
    rule_result: RuleEngineResult,
    max_score: float,
    tau: float = DEFAULT_TAU,
) -> GuardrailResult:
    """Mengevaluasi Aturan R7 (Adaptive Refusal): max Sim(q, d) < tau -> TOLAK_ADAPTIF."""
    if max_score < tau:
        refusal_msg = (
            "Maaf, informasi yang Anda tanyakan berada di luar cakupan pedoman akademik "
            "resmi Program Studi Ilmu Komputer yang tersedia pada basis data kami "
            f"(skor kemiripan tertinggi {max_score:.4f} < ambang batas {tau:.2f}). "
            "Silakan hubungi staf tata usaha program studi untuk informasi lebih lanjut."
        )
        return GuardrailResult(
            aturan_akhir=f"{rule_result.aturan_aktif} -> R7",
            aksi="TOLAK_ADAPTIF",
            lolos_ambang=False,
            pesan_penolakan=refusal_msg,
        )

    return GuardrailResult(
        aturan_akhir=rule_result.aturan_aktif,
        aksi="RETRIEVE_TOP_K",
        lolos_ambang=True,
        pesan_penolakan=None,
    )
