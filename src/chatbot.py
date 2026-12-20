"""Pipeline utama Prototipe v1 (M3): Lapis 1 Rule Engine + Lapis 2 TF-IDF Retriever."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from src.retriever import RetrievedChunk, TfidfRetriever
from src.rules import DEFAULT_TAU, RuleEngineResult, evaluate_r7_guardrail, evaluate_rules

DEFAULT_CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "chunks_akademik.json"


@dataclass
class ChatbotResponse:
    """Keluaran terstruktur dari Prototipe v1 Chatbot FAQ Akademik."""

    query: str
    aturan_akhir: str
    kategori: Optional[str]
    aksi: str
    skor_tertinggi: float
    retrieved_chunks: List[RetrievedChunk]
    jawaban: str
    latensi_ms: float
    rule_trace: RuleEngineResult


class AcademicFAQChatbot:
    """Agen cerdas hibrida dua lapis (Prototipe v1 - Milestone 3)."""

    def __init__(
        self,
        corpus_path: str | Path = DEFAULT_CORPUS_PATH,
        top_k: int = 3,
        tau: float = DEFAULT_TAU,
    ) -> None:
        self.retriever = TfidfRetriever.from_json(corpus_path, default_tau=tau)
        self.top_k = top_k
        self.tau = tau

    def answer(self, query: str) -> ChatbotResponse:
        """Memproses kueri pengguna melalui Lapis 1 (Aturan) dan Lapis 2 (TF-IDF)."""
        start_time = time.perf_counter()

        # Lapis 1: Basis Pengetahuan Aturan (R1-R6)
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
            )

        # Lapis 2: Document Retriever (TF-IDF & Cosine Similarity)
        candidates = self.retriever.retrieve(
            query=query,
            kategori=rule_res.kategori,
            top_k=self.top_k,
        )
        max_score = candidates[0].score if candidates else 0.0

        # Aturan R7 (Adaptive Refusal): max Sim(q, d) < tau -> TOLAK_ADAPTIF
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
                jawaban=guardrail.pesan_penolakan or "Informasi berada di luar cakupan pedoman akademik.",
                latensi_ms=elapsed_ms,
                rule_trace=rule_res,
            )

        # Lolos ambang batas: susun jawaban ekstraktif terstruktur (M3)
        # Catatan M4: pada Prototipe v2, daftar chunk ini akan dikirim ke komponen LLM
        # dengan System Prompt anti-halusinasi untuk sintesis bahasa alami.
        top_chunk = candidates[0].chunk
        lines = [
            f"[{top_chunk.judul_bagian}]",
            top_chunk.isi_teks,
            f"Rujukan resmi: {top_chunk.sumber} (ID: {top_chunk.chunk_id})",
        ]
        if len(candidates) > 1 and candidates[1].score >= self.tau:
            lines.append("\nReferensi pendukung terkait:")
            for item in candidates[1:]:
                if item.score >= self.tau:
                    lines.append(
                        f"- {item.chunk.judul_bagian} ({item.chunk.sumber}, skor={item.score:.4f})"
                    )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return ChatbotResponse(
            query=query,
            aturan_akhir=rule_res.aturan_aktif,
            kategori=rule_res.kategori,
            aksi="RETRIEVE_TOP_K",
            skor_tertinggi=max_score,
            retrieved_chunks=candidates,
            jawaban="\n".join(lines),
            latensi_ms=elapsed_ms,
            rule_trace=rule_res,
        )
