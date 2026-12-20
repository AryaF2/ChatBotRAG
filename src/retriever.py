"""Lapis 2: Document Retriever berbasis TF-IDF dan Cosine Similarity."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.preprocessing import preprocess_text


@dataclass
class AcademicChunk:
    """Representasi satu potongan pasal/dokumen pedoman akademik."""

    chunk_id: str
    kategori: str
    sumber: str
    judul_bagian: str
    isi_teks: str
    kata_kunci: List[str]


@dataclass
class RetrievedChunk:
    """Hasil temu kembali satu chunk beserta skor kemiripan kosinus."""

    chunk: AcademicChunk
    score: float


class TfidfRetriever:
    """Mesin pencari dokumen leksikal menggunakan pembobotan TF-IDF dan Cosine Similarity."""

    def __init__(self, chunks: Sequence[AcademicChunk], default_tau: float = 0.20) -> None:
        if not chunks:
            raise ValueError("Korpus chunks tidak boleh kosong.")
        self.chunks: List[AcademicChunk] = list(chunks)
        self.default_tau = default_tau
        self._num_docs = len(self.chunks)
        self._doc_tokens: List[List[str]] = []
        self._idf: Dict[str, float] = {}
        self._doc_vectors: List[Dict[str, float]] = []
        self._doc_norms: List[float] = []
        self._build_index()

    @classmethod
    def from_json(cls, json_path: str | Path, default_tau: float = 0.20) -> "TfidfRetriever":
        """Memuat korpus dari file JSON terstruktur dan membangun indeks TF-IDF."""
        path = Path(json_path)
        with path.open("r", encoding="utf-8") as f:
            raw_items = json.load(f)

        chunks = [
            AcademicChunk(
                chunk_id=item["chunk_id"],
                kategori=item["kategori"],
                sumber=item["sumber"],
                judul_bagian=item["judul_bagian"],
                isi_teks=item["isi_teks"],
                kata_kunci=list(item.get("kata_kunci", [])),
            )
            for item in raw_items
        ]
        return cls(chunks=chunks, default_tau=default_tau)

    def _chunk_to_text(self, chunk: AcademicChunk) -> str:
        """Menggabungkan field relevan pada chunk untuk diindeks."""
        keywords = " ".join(chunk.kata_kunci)
        return f"{chunk.judul_bagian} {chunk.isi_teks} {keywords}"

    def _build_index(self) -> None:
        """Menghitung DF, IDF, dan vektor TF-IDF untuk seluruh korpus."""
        df_counter: Counter[str] = Counter()
        self._doc_tokens = []

        for chunk in self.chunks:
            tokens = preprocess_text(self._chunk_to_text(chunk), use_stemming=True)
            self._doc_tokens.append(tokens)
            for unique_term in set(tokens):
                df_counter[unique_term] += 1

        # Formulasi M2: idf(t) = log(N / (1 + df(t))) dengan batas bawah 0.0
        self._idf = {
            term: max(0.0, math.log(self._num_docs / (1.0 + df)))
            for term, df in df_counter.items()
        }

        self._doc_vectors = []
        self._doc_norms = []
        for tokens in self._doc_tokens:
            vec = self._vectorize_tokens(tokens)
            self._doc_vectors.append(vec)
            self._doc_norms.append(self._l2_norm(vec))

    def _vectorize_tokens(self, tokens: Sequence[str]) -> Dict[str, float]:
        """Membentuk vektor TF-IDF dari daftar token."""
        if not tokens:
            return {}
        tf_counts = Counter(tokens)
        vector: Dict[str, float] = {}
        for term, tf in tf_counts.items():
            idf = self._idf.get(term, 0.0)
            if idf > 0.0:
                vector[term] = float(tf) * idf
        return vector

    @staticmethod
    def _l2_norm(vector: Dict[str, float]) -> float:
        """Menghitung norma Euclidean (L2) dari vektor jarang."""
        return math.sqrt(sum(w * w for w in vector.values()))

    @staticmethod
    def _cosine_similarity(
        vec_a: Dict[str, float], norm_a: float, vec_b: Dict[str, float], norm_b: float
    ) -> float:
        """Menghitung Cosine Similarity antara dua vektor TF-IDF."""
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        dot_product = sum(weight * vec_b.get(term, 0.0) for term, weight in vec_a.items())
        return dot_product / (norm_a * norm_b)

    def retrieve(
        self,
        query: str,
        kategori: Optional[str] = None,
        top_k: int = 3,
    ) -> List[RetrievedChunk]:
        """Mengambil top-k chunk paling relevan berdasarkan kategori (atau K-ALL)."""
        query_tokens = preprocess_text(query, use_stemming=True)
        query_vec = self._vectorize_tokens(query_tokens)
        query_norm = self._l2_norm(query_vec)

        results: List[RetrievedChunk] = []
        filter_by_category = kategori is not None and kategori != "K-ALL"

        for idx, chunk in enumerate(self.chunks):
            if filter_by_category and chunk.kategori != kategori:
                continue
            score = self._cosine_similarity(
                query_vec, query_norm, self._doc_vectors[idx], self._doc_norms[idx]
            )
            results.append(RetrievedChunk(chunk=chunk, score=score))

        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]
