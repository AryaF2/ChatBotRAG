"""Antarmuka CLI untuk menjalankan Prototipe v1 Chatbot FAQ Akademik (M3)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chatbot import AcademicFAQChatbot  # noqa: E402


def _print_response(resp) -> None:
    print("-" * 70)
    print(f"Kueri          : {resp.query}")
    print(f"Aturan Aktif   : {resp.aturan_akhir}")
    print(f"Kategori       : {resp.kategori}")
    print(f"Aksi           : {resp.aksi}")
    print(f"Skor Maksimal  : {resp.skor_tertinggi:.4f}")
    print(f"Latensi        : {resp.latensi_ms:.2f} ms")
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
        description="Prototipe v1 Chatbot FAQ Akademik Prodi Ilmu Komputer (M3)."
    )
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        default=None,
        help="Jalankan satu kueri langsung lalu keluar.",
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

    bot = AcademicFAQChatbot(top_k=args.top_k, tau=args.tau)

    if args.query is not None:
        resp = bot.answer(args.query)
        _print_response(resp)
        return 0

    print("=== Chatbot FAQ Akademik Program Studi Ilmu Komputer (Prototipe v1 - M3) ===")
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
