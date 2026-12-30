"""Antarmuka CLI untuk menjalankan Prototipe v1/v2 Chatbot FAQ Akademik (M3-M4)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chatbot import VALID_MODES, AcademicFAQChatbot  # noqa: E402


def _print_response(resp) -> None:
    print("-" * 70)
    print(f"Mode           : {resp.mode}")
    print(f"Kueri          : {resp.query}")
    print(f"Aturan Aktif   : {resp.aturan_akhir}")
    print(f"Kategori       : {resp.kategori}")
    print(f"Aksi           : {resp.aksi}")
    print(f"Skor Maksimal  : {resp.skor_tertinggi:.4f}")
    print(f"Latensi Total  : {resp.latensi_ms:.2f} ms")
    if resp.llm_called:
        print(
            f"LLM Usage      : model={resp.llm_model} | "
            f"prompt={resp.prompt_tokens} | output={resp.output_tokens} | "
            f"total={resp.total_tokens} | llm_latency={resp.llm_latency_ms:.2f} ms"
        )
        if resp.llm_error:
            print(f"LLM Error      : {resp.llm_error}")
    if resp.retrieved_chunks:
        chunk_info = ", ".join(
            f"{rc.chunk.chunk_id} ({rc.score:.4f})" for rc in resp.retrieved_chunks
        )
        print(f"Top-K Chunks   : {chunk_info}")
    print("Jawaban        :")
    print(resp.jawaban)
    print("-" * 70)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prototipe v1/v2 Chatbot FAQ Akademik Prodi Ilmu Komputer (M3-M4)."
    )
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        default=None,
        help="Jalankan satu kueri langsung lalu keluar.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=VALID_MODES,
        default="rag",
        help="Mode eksekusi: 'rag' (Prototipe v2), 'baseline' (LLM tanpa RAG), atau 'v1' (lokal tanpa LLM).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override nama model Gemini (default dari GEMINI_MODEL atau gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.20,
        help="Ambang batas kemiripan kosinus untuk penolakan adaptif (default: 0.20).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Jumlah chunk teratas yang diambil (default: 3).",
    )
    args = parser.parse_args()

    bot = AcademicFAQChatbot(
        top_k=args.top_k,
        tau=args.tau,
        mode=args.mode,
        model=args.model,
    )

    if args.query is not None:
        resp = bot.answer(args.query)
        _print_response(resp)
        return 0

    print(
        f"=== Chatbot FAQ Akademik Prodi Ilmu Komputer (Mode: {args.mode.upper()}) ==="
    )
    print("Ketik pertanyaan akademik Anda, atau ketik 'keluar' / 'exit' untuk berhenti.\n")

    while True:
        try:
            user_input = input("Mahasiswa > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSelesai.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"keluar", "exit", "quit"}:
            print("Terima kasih telah menggunakan layanan FAQ Akademik.")
            break

        resp = bot.answer(user_input)
        _print_response(resp)

    return 0


if __name__ == "__main__":
    sys.exit(main())
