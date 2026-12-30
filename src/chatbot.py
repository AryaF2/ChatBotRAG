"""Pipeline utama Prototipe v1/v2 (M3-M4): Rule Engine + TF-IDF Retriever + Gemini LLM."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from src.llm_generator import generate_baseline_answer, generate_rag_answer
from src.retriever import RetrievedChunk, TfidfRetriever
from src.rules import DEFAULT_TAU, RuleEngineResult, evaluate_r7_guardrail, evaluate_rules

DEFAULT_CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "chunks_akademik.json"
VALID_MODES = ("rag", "baseline", "v1")


@dataclass
class ChatbotResponse:
    """Keluaran terstruktur dari Chatbot FAQ Akademik (Prototipe v1 & v2)."""

    query: str
    aturan_akhir: str
    kategori: Optional[str]
    aksi: str
    skor_tertinggi: float
    retrieved_chunks: List[RetrievedChunk]
    jawaban: str
    latensi_ms: float
    rule_trace: Optional[RuleEngineResult]
    mode: str = "v1"
    llm_called: bool = False
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_latency_ms: float = 0.0
    llm_model: Optional[str] = None
    llm_error: Optional[str] = None


class AcademicFAQChatbot:
    """Agen cerdas hibrida dua lapis dengan dukungan mode v1, rag, dan baseline."""

    def __init__(
        self,
        corpus_path: str | Path = DEFAULT_CORPUS_PATH,
        top_k: int = 3,
        tau: float = DEFAULT_TAU,
        mode: str = "v1",
        model: Optional[str] = None,
    ) -> None:
        normalized_mode = mode.lower().strip()
        if normalized_mode not in VALID_MODES:
            raise ValueError(
                f"Mode tidak valid: '{mode}'. Pilih salah satu dari: {', '.join(VALID_MODES)}."
            )
        self.retriever = TfidfRetriever.from_json(corpus_path, default_tau=tau)
        self.top_k = top_k
        self.tau = tau
        self.mode = normalized_mode
        self.model = model

    @staticmethod
    def _build_v1_answer(candidates: List[RetrievedChunk], tau: float) -> str:
        """Menyusun jawaban ekstraktif lokal (Prototipe v1 - M3)."""
        top_chunk = candidates[0].chunk
        lines = [
            f"[{top_chunk.judul_bagian}]",
            top_chunk.isi_teks,
            f"Rujukan resmi: {top_chunk.sumber} (ID: {top_chunk.chunk_id})",
        ]
        if len(candidates) > 1 and candidates[1].score >= tau:
            lines.append("\nReferensi pendukung terkait:")
            for item in candidates[1:]:
                if item.score >= tau:
                    lines.append(
                        f"- {item.chunk.judul_bagian} ({item.chunk.sumber}, skor={item.score:.4f})"
                    )
        return "\n".join(lines)

    def answer(self, query: str, mode: Optional[str] = None) -> ChatbotResponse:
        """Memproses kueri sesuai mode: 'v1' (lokal), 'rag' (v2), atau 'baseline' (zero-shot)."""
        active_mode = (mode if mode is not None else self.mode).lower().strip()
        if active_mode not in VALID_MODES:
            raise ValueError(
                f"Mode tidak valid: '{active_mode}'. Pilih salah satu dari: {', '.join(VALID_MODES)}."
            )

        start_time = time.perf_counter()

        # Mode Baseline: panggil LLM langsung tanpa aturan, tanpa retrieval, dan tanpa guardrail
        if active_mode == "baseline":
            llm_res = generate_baseline_answer(query=query, model=self.model)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return ChatbotResponse(
                query=query,
                aturan_akhir="NONE (BASELINE)",
                kategori=None,
                aksi="BASELINE_LLM",
                skor_tertinggi=0.0,
                retrieved_chunks=[],
                jawaban=llm_res.jawaban,
                latensi_ms=elapsed_ms,
                rule_trace=None,
                mode="baseline",
                llm_called=True,
                prompt_tokens=llm_res.prompt_tokens,
                output_tokens=llm_res.output_tokens,
                total_tokens=llm_res.total_tokens,
                llm_latency_ms=llm_res.llm_latency_ms,
                llm_model=llm_res.model,
                llm_error=llm_res.error,
            )

        # Lapis 1: Basis Pengetahuan Aturan (R1-R6) — selalu dievaluasi di lokal
        rule_res = evaluate_rules(query)

        if rule_res.aksi == "MINTA_KLARIFIKASI":
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return ChatbotResponse(
                query=query,
                aturan_akhir="R1",
                kategori=None,
                aksi="MINTA_KLARIFIKASI",
                skor_tertinggi=0.0,
                retrieved_chunks=[],
                jawaban=rule_res.pesan_klarifikasi or "Mohon perjelas pertanyaan Anda.",
                latensi_ms=elapsed_ms,
                rule_trace=rule_res,
                mode=active_mode,
                llm_called=False,
            )

        # Lapis 2: Document Retriever (TF-IDF & Cosine Similarity)
        candidates = self.retriever.retrieve(
            query=query,
            kategori=rule_res.kategori,
            top_k=self.top_k,
        )
        max_score = candidates[0].score if candidates else 0.0

        # Aturan R7 (Adaptive Refusal): skor < tau -> TOLAK_ADAPTIF di lokal tanpa panggil LLM
        guardrail = evaluate_r7_guardrail(rule_res, max_score=max_score, tau=self.tau)
        if not guardrail.lolos_ambang:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return ChatbotResponse(
                query=query,
                aturan_akhir=guardrail.aturan_akhir,
                kategori=rule_res.kategori,
                aksi=guardrail.aksi,
                skor_tertinggi=max_score,
                retrieved_chunks=candidates,
                jawaban=guardrail.pesan_penolakan
                or "Informasi berada di luar cakupan pedoman akademik.",
                latensi_ms=elapsed_ms,
                rule_trace=rule_res,
                mode=active_mode,
                llm_called=False,
            )

        # Lolos ambang batas (RETRIEVE_TOP_K)
        if active_mode == "rag":
            relevant_chunks = [rc for rc in candidates if rc.score >= self.tau]
            llm_res = generate_rag_answer(
                query=query,
                retrieved_chunks=relevant_chunks,
                model=self.model,
            )
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return ChatbotResponse(
                query=query,
                aturan_akhir=rule_res.aturan_aktif,
                kategori=rule_res.kategori,
                aksi="RETRIEVE_TOP_K",
                skor_tertinggi=max_score,
                retrieved_chunks=candidates,
                jawaban=llm_res.jawaban,
                latensi_ms=elapsed_ms,
                rule_trace=rule_res,
                mode="rag",
                llm_called=True,
                prompt_tokens=llm_res.prompt_tokens,
                output_tokens=llm_res.output_tokens,
                total_tokens=llm_res.total_tokens,
                llm_latency_ms=llm_res.llm_latency_ms,
                llm_model=llm_res.model,
                llm_error=llm_res.error,
            )

        # Mode v1 (ekstraktif lokal tanpa LLM)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return ChatbotResponse(
            query=query,
            aturan_akhir=rule_res.aturan_aktif,
            kategori=rule_res.kategori,
            aksi="RETRIEVE_TOP_K",
            skor_tertinggi=max_score,
            retrieved_chunks=candidates,
            jawaban=self._build_v1_answer(candidates, tau=self.tau),
            latensi_ms=elapsed_ms,
            rule_trace=rule_res,
            mode="v1",
            llm_called=False,
        )
