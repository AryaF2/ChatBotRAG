# Laporan Singkat Hasil Uji Awal — Milestone 3 (Prototipe v1)

- **Peran Penguji:** Rizqy Hergiansyah (Algorithm Engineer — Rule Engine & Document Retrieval)
- **Komponen yang Diuji:** Prapemrosesan Teks + Lapis 1 (Basis Aturan `R1`–`R6`) + Lapis 2 (TF-IDF & Cosine Similarity + `R7`, $k=3$, $\tau=0.20$)
- **Hasil Kasus Uji M2 (`data/test_cases_m2.json`):** 8/8 BERHASIL (100.0%)
- **Hasil Total (+ Kasus Batas):** 11/11 BERHASIL (100.0%)
- **Rata-rata Latensi:** 0.10 ms (target M2: <= 1500 ms)

## Rincian Hasil per Kasus Uji

| ID | Tipe Kasus | Aturan (Aktual / Target) | Kategori (Aktual / Target) | Aksi (Aktual / Target) | Skor Maks | Latensi (ms) | Status |
|---|---|---|---|---|---:|---:|---|
| TC-01 | In-Domain (K-02) | R3 / R3 | K-02 / K-02 | RETRIEVE_TOP_K / RETRIEVE_TOP_K | 0.6769 | 0.19 | **BERHASIL** |
| TC-02 | In-Domain (K-01) | R2 / R2 | K-01 / K-01 | RETRIEVE_TOP_K / RETRIEVE_TOP_K | 0.5511 | 0.13 | **BERHASIL** |
| TC-03 | In-Domain (K-03) | R4 / R4 | K-03 / K-03 | RETRIEVE_TOP_K / RETRIEVE_TOP_K | 0.6495 | 0.13 | **BERHASIL** |
| TC-04 | Parafrasa (K-03) | R4 / R4 | K-03 / K-03 | RETRIEVE_TOP_K / RETRIEVE_TOP_K | 0.5595 | 0.14 | **BERHASIL** |
| TC-05 | Parafrasa (K-04) | R5 / R5 | K-04 / K-04 | RETRIEVE_TOP_K / RETRIEVE_TOP_K | 0.7750 | 0.11 | **BERHASIL** |
| TC-06 | Ambigu (Guardrail) | R1 / R1 | null / null | MINTA_KLARIFIKASI / MINTA_KLARIFIKASI | 0.0000 | 0.04 | **BERHASIL** |
| TC-07 | Out-of-Scope (Umum) | R6 -> R7 / R6 -> R7 | K-ALL / K-ALL | TOLAK_ADAPTIF / TOLAK_ADAPTIF | 0.0000 | 0.12 | **BERHASIL** |
| TC-08 | Out-of-Scope (Eksternal) | R6 -> R7 / R6 -> R7 | K-ALL / K-ALL | TOLAK_ADAPTIF / TOLAK_ADAPTIF | 0.0000 | 0.11 | **BERHASIL** |
| EDGE-01 | Batas (String Kosong) | R1 / R1 | null / null | MINTA_KLARIFIKASI / MINTA_KLARIFIKASI | 0.0000 | 0.03 | **BERHASIL** |
| EDGE-02 | Batas (Simbol Saja) | R1 / R1 | null / null | MINTA_KLARIFIKASI / MINTA_KLARIFIKASI | 0.0000 | 0.03 | **BERHASIL** |
| EDGE-03 | Batas (1 Kata Domain) | R1 / R1 | null / null | MINTA_KLARIFIKASI / MINTA_KLARIFIKASI | 0.0000 | 0.03 | **BERHASIL** |

## Rencana Peran Komponen LLM (Menuju Milestone 4)

1. **Sintesis Jawaban Terkendali:** Pada Prototipe v2 (M4), potongan pasal *top-k* yang lolos Lapis 1 (`R1`–`R6`) dan ambang batas Lapis 2 (`skor >= 0,20`) akan diteruskan ke LLM menggunakan *System Prompt* anti-halusinasi.
2. **Guardrail Lokal Tetap Prioritas:** Kueri ambigu (`R1`) dan kueri di luar cakupan (`R7`) tetap ditangani secara deterministik di lokal tanpa memanggil API LLM.
3. **Sitasi Wajib:** LLM hanya bertugas menyusun penjelasan bahasa alami yang ramah mahasiswa berdasarkan konteks pasal yang diberikan beserta sitasi resmi.
