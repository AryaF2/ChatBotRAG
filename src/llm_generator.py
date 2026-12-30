"""Modul Generative AI / LLM (Google Gemini API) untuk Prototipe v2 (Milestone 4)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from src.retriever import RetrievedChunk

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - fallback jika python-dotenv belum terpasang
    load_dotenv = None

try:
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - fallback jika google-genai belum terpasang
    genai = None
    genai_errors = None
    genai_types = None

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
RETRY_BACKOFF_SECONDS: tuple[int, ...] = (2, 4, 8)

# Strict Grounding System Prompt (Anti-Halusinasi) sesuai rancangan M2 & ketentuan M4
RAG_SYSTEM_PROMPT = (
    "Anda adalah asisten informasi akademik resmi Program Studi Ilmu Komputer "
    "Universitas Pertamina.\n"
    "Aturan wajib:\n"
    "1. Jawab pertanyaan mahasiswa HANYA berdasarkan potongan dokumen pedoman yang "
    "diberikan pada bagian KONTEKS.\n"
    "2. DILARANG KERAS mengarang, menebak, atau menambahkan informasi, angka, syarat, "
    "atau jadwal apa pun dari pengetahuan di luar KONTEKS.\n"
    "3. WAJIB menyertakan sitasi resmi berupa nama sumber dokumen dan chunk_id pada "
    "jawaban (format: Sumber: <sumber> [ID: <chunk_id>]).\n"
    "4. Jika informasi pada KONTEKS tidak cukup untuk menjawab pertanyaan secara pasti, "
    "katakan secara jujur bahwa informasi tersebut tidak tercantum dalam pedoman yang "
    "tersedia dan sarankan mahasiswa menghubungi staf tata usaha Program Studi Ilmu Komputer.\n"
    "5. Gunakan bahasa Indonesia yang jelas, ringkas, sopan, dan mudah dipahami mahasiswa."
)


@dataclass
class LLMGenerationResult:
    """Hasil pemanggilan LLM beserta statistik token dan latensi."""

    jawaban: str
    prompt_tokens: int
    output_tokens: int
    total_tokens: int
    llm_latency_ms: float
    model: str
    error: Optional[str] = None


def _load_env() -> None:
    """Memuat file .env di akar repositori jika python-dotenv tersedia."""
    if load_dotenv is not None:
        load_dotenv(dotenv_path=ROOT_DIR / ".env", override=False)


def _resolve_config(model_override: Optional[str] = None) -> tuple[str, str]:
    """Membaca GEMINI_API_KEY dan GEMINI_MODEL dari environment / .env."""
    _load_env()
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    model_name = (
        model_override
        or os.getenv("GEMINI_MODEL")
        or DEFAULT_GEMINI_MODEL
    ).strip()
    return api_key, model_name


def _format_chunks_context(retrieved_chunks: Sequence[RetrievedChunk]) -> str:
    """Menyusun potongan pasal hasil retrieval ke blok KONTEKS terstruktur."""
    blocks = []
    for idx, item in enumerate(retrieved_chunks, start=1):
        chunk = item.chunk
        blocks.append(
            f"[Dokumen {idx}]\n"
            f"chunk_id: {chunk.chunk_id}\n"
            f"kategori: {chunk.kategori}\n"
            f"sumber: {chunk.sumber}\n"
            f"judul_bagian: {chunk.judul_bagian}\n"
            f"skor_kemiripan: {item.score:.4f}\n"
            f"isi_teks: {chunk.isi_teks}"
        )
    return "\n\n".join(blocks)


def _extract_usage(response) -> tuple[int, int, int]:
    """Mengambil prompt_tokens, output_tokens, dan total_tokens dari usage_metadata."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0, 0
    prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    total_tokens = int(
        getattr(usage, "total_token_count", 0) or (prompt_tokens + output_tokens)
    )
    return prompt_tokens, output_tokens, total_tokens


def _is_retryable_error(exc: Exception) -> bool:
    """Memeriksa apakah error Gemini bersifat sementara (429 / 503) dan layak dicoba ulang."""
    status_code = getattr(exc, "code", None)
    exc_msg = str(exc)
    return (
        status_code in (429, 503)
        or "RESOURCE_EXHAUSTED" in exc_msg
        or "UNAVAILABLE" in exc_msg
        or "429" in exc_msg
        or "503" in exc_msg
    )


def _call_gemini(
    contents: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.2,
    model: Optional[str] = None,
) -> LLMGenerationResult:
    """Menjalankan pemanggilan Google Gemini API dengan retry backoff dan penanganan error."""
    api_key, model_name = _resolve_config(model_override=model)

    if genai is None or genai_types is None:
        return LLMGenerationResult(
            jawaban=(
                "[Error Konfigurasi] SDK 'google-genai' belum terpasang. "
                "Jalankan: pip install -r requirements.txt"
            ),
            prompt_tokens=0,
            output_tokens=0,
            total_tokens=0,
            llm_latency_ms=0.0,
            model=model_name,
            error="MISSING_SDK",
        )

    if not api_key:
        return LLMGenerationResult(
            jawaban=(
                "[Error Konfigurasi] GEMINI_API_KEY belum diset. "
                "Tambahkan GEMINI_API_KEY pada environment variable atau file .env."
            ),
            prompt_tokens=0,
            output_tokens=0,
            total_tokens=0,
            llm_latency_ms=0.0,
            model=model_name,
            error="MISSING_API_KEY",
        )

    config_kwargs = {"temperature": temperature}
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    config = genai_types.GenerateContentConfig(**config_kwargs)

    start_time = time.perf_counter()
    client = genai.Client(api_key=api_key)
    max_retries = len(RETRY_BACKOFF_SECONDS)

    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            llm_latency_ms = (time.perf_counter() - start_time) * 1000.0
            prompt_tokens, output_tokens, total_tokens = _extract_usage(response)
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                return LLMGenerationResult(
                    jawaban=(
                        "[Error API] Model Gemini mengembalikan respons kosong. "
                        "Silakan coba ulangi pertanyaan Anda."
                    ),
                    prompt_tokens=prompt_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                    llm_latency_ms=llm_latency_ms,
                    model=model_name,
                    error="EMPTY_RESPONSE",
                )
            return LLMGenerationResult(
                jawaban=text,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                llm_latency_ms=llm_latency_ms,
                model=model_name,
                error=None,
            )
        except Exception as exc:
            if _is_retryable_error(exc) and attempt < max_retries:
                time.sleep(RETRY_BACKOFF_SECONDS[attempt])
                continue

            llm_latency_ms = (time.perf_counter() - start_time) * 1000.0
            status_code = getattr(exc, "code", None)
            exc_msg = str(exc)

            if (
                status_code == 429
                or "RESOURCE_EXHAUSTED" in exc_msg
                or "429" in exc_msg
            ):
                return LLMGenerationResult(
                    jawaban=(
                        "[Error Rate Limit] Kuota atau batas kecepatan permintaan Gemini API "
                        f"terlampaui (HTTP 429) setelah {attempt} kali percobaan ulang. "
                        "Silakan tunggu beberapa saat lalu coba lagi."
                    ),
                    prompt_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    llm_latency_ms=llm_latency_ms,
                    model=model_name,
                    error="RATE_LIMIT",
                )

            if (
                status_code == 503
                or "UNAVAILABLE" in exc_msg
                or "503" in exc_msg
            ):
                return LLMGenerationResult(
                    jawaban=(
                        "[Error Layanan Sementara] Server Gemini API sedang sibuk atau "
                        f"tidak tersedia (HTTP 503) setelah {attempt} kali percobaan ulang. "
                        "Silakan coba beberapa saat lagi."
                    ),
                    prompt_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    llm_latency_ms=llm_latency_ms,
                    model=model_name,
                    error="SERVICE_UNAVAILABLE",
                )

            if (
                status_code in (401, 403)
                or "API_KEY_INVALID" in exc_msg
                or "PERMISSION_DENIED" in exc_msg
            ):
                return LLMGenerationResult(
                    jawaban=(
                        "[Error Autentikasi] GEMINI_API_KEY tidak valid atau tidak memiliki "
                        "izin akses ke model yang dipilih."
                    ),
                    prompt_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    llm_latency_ms=llm_latency_ms,
                    model=model_name,
                    error="AUTH_ERROR",
                )

            error_type = (
                "API_ERROR"
                if (genai_errors is not None and isinstance(exc, genai_errors.APIError))
                else "UNEXPECTED_ERROR"
            )
            return LLMGenerationResult(
                jawaban=f"[Error API Gemini] Gagal menghasilkan jawaban: {exc_msg}",
                prompt_tokens=0,
                output_tokens=0,
                total_tokens=0,
                llm_latency_ms=llm_latency_ms,
                model=model_name,
                error=error_type,
            )


def generate_rag_answer(
    query: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    model: Optional[str] = None,
) -> LLMGenerationResult:
    """Menyusun jawaban RAG terkendali HANYA berdasarkan retrieved_chunks + sitasi resmi."""
    if not retrieved_chunks:
        _, model_name = _resolve_config(model_override=model)
        return LLMGenerationResult(
            jawaban=(
                "Informasi tidak tersedia pada konteks pedoman akademik yang diberikan. "
                "Silakan hubungi staf tata usaha Program Studi Ilmu Komputer."
            ),
            prompt_tokens=0,
            output_tokens=0,
            total_tokens=0,
            llm_latency_ms=0.0,
            model=model_name,
            error="EMPTY_CONTEXT",
        )

    context_block = _format_chunks_context(retrieved_chunks)
    user_prompt = (
        f"KONTEKS:\n{context_block}\n\n"
        f"PERTANYAAN MAHASISWA:\n{query}\n\n"
        "Jawab hanya berdasarkan KONTEKS di atas dan cantumkan sitasi resmi "
        "(nama sumber dan chunk_id)."
    )
    return _call_gemini(
        contents=user_prompt,
        system_instruction=RAG_SYSTEM_PROMPT,
        temperature=0.2,
        model=model,
    )


def generate_baseline_answer(
    query: str,
    model: Optional[str] = None,
) -> LLMGenerationResult:
    """Memanggil Gemini langsung tanpa konteks chunks dan tanpa guardrail (Baseline 2)."""
    return _call_gemini(
        contents=query,
        system_instruction=None,
        temperature=0.7,
        model=model,
    )
