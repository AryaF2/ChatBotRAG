"""Modul prapemrosesan teks bahasa Indonesia untuk Chatbot FAQ Akademik."""

from __future__ import annotations

import re
from typing import List

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

    _SASTRAWI_STEMMER = StemmerFactory().create_stemmer()
except ImportError:
    _SASTRAWI_STEMMER = None

# Stopword bahasa Indonesia yang umum muncul pada kueri FAQ tanpa mengubah makna domain.
INDONESIAN_STOPWORDS = frozenset(
    {
        "yang",
        "di",
        "ke",
        "dari",
        "pada",
        "dalam",
        "untuk",
        "dengan",
        "dan",
        "atau",
        "serta",
        "ini",
        "itu",
        "tersebut",
        "adalah",
        "ialah",
        "yaitu",
        "yakni",
        "sebagai",
        "oleh",
        "akan",
        "sudah",
        "telah",
        "sedang",
        "masih",
        "bisa",
        "dapat",
        "boleh",
        "harus",
        "wajib",
        "perlu",
        "kalau",
        "jika",
        "bila",
        "apabila",
        "mau",
        "ingin",
        "saya",
        "aku",
        "kami",
        "kita",
        "anda",
        "kamu",
        "mereka",
        "dia",
        "ia",
        "nya",
        "saja",
        "aja",
        "biar",
        "agar",
        "supaya",
        "tentang",
        "mengenai",
        "terkait",
        "seputar",
        "ada",
        "tidak",
        "tak",
        "bukan",
        "juga",
        "pun",
        "lagi",
        "lebih",
        "paling",
        "sangat",
        "cukup",
        "hanya",
        "seperti",
        "bagaimana",
        "apa",
        "siapa",
        "kapan",
        "dimana",
        "mana",
        "berapa",
        "mengapa",
        "kenapa",
        "tolong",
        "mohon",
        "coba",
        "ya",
        "dong",
        "sih",
        "kah",
        "lah",
        "tah",
        "para",
        "setiap",
        "masing",
        "suatu",
        "sebuah",
        "secara",
        "hingga",
        "sampai",
        "antara",
        "melalui",
        "atas",
        "bawah",
        "lalu",
        "kemudian",
    }
)

# Kata tanya yang menandakan kueri memiliki maksud pertanyaan formal.
QUESTION_WORDS = frozenset(
    {
        "apa",
        "apakah",
        "bagaimana",
        "gimana",
        "berapa",
        "kapan",
        "siapa",
        "dimana",
        "mana",
        "mengapa",
        "kenapa",
        "syarat",
        "prosedur",
        "cara",
        "ketentuan",
        "aturan",
        "batas",
        "jadwal",
    }
)

_SUFFIXES = ("kannya", "annya", "inya", "lah", "kah", "tah", "pun", "nya", "kan", "an", "i")
_PREFIXES = ("meng", "meny", "mend", "ment", "mem", "men", "me", "peng", "peny", "pem", "pen", "pe", "ber", "bel", "be", "ter", "di", "ke", "se")


def _lightweight_stem(token: str) -> str:
    """Stemmer ringan bahasa Indonesia sebagai fallback jika Sastrawi tidak terpasang."""
    if len(token) <= 4:
        return token

    word = token
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break

    for prefix in _PREFIXES:
        if word.startswith(prefix) and len(word) - len(prefix) >= 3:
            word = word[len(prefix) :]
            break

    return word


def stem_token(token: str) -> str:
    """Mengubah token menjadi bentuk dasar menggunakan Sastrawi atau fallback ringan."""
    if _SASTRAWI_STEMMER is not None:
        return _SASTRAWI_STEMMER.stem(token)
    return _lightweight_stem(token)


def clean_text(text: str) -> str:
    """Melakukan case folding dan pembersihan karakter non-alfanumerik."""
    lowered = text.lower()
    # Pertahankan huruf, angka, dan spasi
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize(text: str) -> List[str]:
    """Memecah teks bersih menjadi daftar token."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return cleaned.split()


def preprocess_text(text: str, use_stemming: bool = True) -> List[str]:
    """Menjalankan pipeline prapemrosesan lengkap: normalisasi, stopword removal, dan stemming."""
    raw_tokens = tokenize(text)
    processed: List[str] = []
    for tok in raw_tokens:
        if tok in INDONESIAN_STOPWORDS:
            continue
        norm = stem_token(tok) if use_stemming else tok
        if norm and norm not in INDONESIAN_STOPWORDS:
            processed.append(norm)
    return processed
