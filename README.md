# Chatbot FAQ Akademik Program Studi

Proyek Mini Mata Kuliah **Kecerdasan Artifisial (52336)** — Semester Ganjil 2026/2027  
Program Studi Ilmu Komputer, Fakultas Sains dan Ilmu Komputer, Universitas Pertamina  
Dosen Pengampu: Ade Irawan, Ph.D.

## Gambaran Umum
Sistem ini dirancang sebagai agen cerdas tanya jawab FAQ akademik program studi dengan pendekatan hibrida dua lapis: **basis pengetahuan aturan (logika proposisional)** untuk *routing* domain dan *guardrail*, serta **pencarian dokumen leksikal (TF-IDF & Cosine Similarity)** pada korpus pedoman akademik terstruktur. Pada tahap integrasi berikutnya, hasil pencarian yang lolos ambang batas akan dipadukan dengan **komponen LLM (RAG sederhana)** agar jawaban tetap faktual, disertai rujukan bagian/pasal resmi, serta memiliki mekanisme klarifikasi maupun penolakan adaptif (*adaptive refusal*) saat informasi tidak tersedia.

## Anggota Kelompok & Pembagian Peran
- **Arya Faqih Dwi Chandra (105225017)** — Project Lead & Ethics / Documentation
- **Rizqy Hergiansyah (105224010)** — Algorithm Engineer (Rule Engine & Document Retrieval)
- **Ataqah Ramadhan WP (105224022)** — LLM Engineer & Data / Evaluation

## Status Milestone
- [x] **M1 (Proposal & Pemodelan Masalah):** Penyusunan proposal, perumusan PEAS dan karakteristik lingkungan, rancangan awal representasi pengetahuan dua lapis, pembagian peran, dan inisialisasi repositori.
- [x] **M2 (Rancangan Solusi & Data):** Diagram arsitektur sistem, komparasi & justifikasi teknik AI inti, formulasi aturan logika proposisional (`R1`–`R7`) & pembobotan TF-IDF, skema korpus pedoman akademik, skenario kasus uji awal, serta rencana metrik evaluasi dan *baseline*.
- [x] **M3 (Prototipe v1 — Teknik Inti):** Implementasi prapemrosesan teks, basis aturan logika proposisional (`R1`–`R6`), pencarian dokumen TF-IDF & Cosine Similarity + penolakan adaptif (`R7`), antarmuka CLI, serta pengujian otomatis pada 8 kasus uji M2 dan 3 kasus batas (`eval/hasil_uji_m3.md`).
- [ ] **M4 (Prototipe v2 — Integrasi LLM & Evaluasi Kinerja):** Integrasi RAG sederhana, dokumentasi prompt, evaluasi kinerja (≥ 20 kasus uji vs. *baseline*), dan analisis kegagalan/halusinasi.
- [ ] **M5 (Evaluasi Etika & Finalisasi):** Evaluasi etika (≥ 3 kriteria, termasuk halusinasi dan akurasi informasi), laporan akhir, slide, dan rilis `v1.0`.

## Ringkasan Rancangan Sistem (M2)
- **Lapis 1 — Basis Pengetahuan Aturan (Logika Proposisional):** Mengklasifikasikan intensi kueri ke kategori domain (`K-01` Administrasi Cuti, `K-02` Beban Studi & KRS, `K-03` KP & Tugas Akhir, `K-04` Kelulusan & Yudisium, `K-ALL` Pencarian Umum) serta menangani kueri ambigu melalui aturan klarifikasi (`R1`).
- **Lapis 2 — Document Retriever (TF-IDF & Cosine Similarity):** Mencari potongan pasal pedoman teratas (*top-3*) dan menerapkan ambang batas kemiripan ($\tau = 0,20$) untuk memicu penolakan adaptif (`R7`) pada pertanyaan di luar cakupan pedoman.
- **Komponen Generative AI / LLM (Rencana M4):** Menyusun jawaban bahasa alami secara ketat berdasarkan potongan pasal yang lolos ambang batas beserta sitasi resminya.

## Cara Menjalankan Prototipe v1 (Milestone 3)

### Prasyarat
- **Python 3.10+** (tidak memerlukan dependensi pihak ketiga wajib; seluruh teknik AI inti berjalan dengan pustaka standar Python).
- *(Opsional)* `PySastrawi` untuk *stemming* bahasa Indonesia berbasis kamus. Jika tidak terpasang, sistem otomatis menggunakan *lightweight Indonesian stemmer* bawaan pada `src/preprocessing.py`.

```bash
# Opsional: memasang Sastrawi
pip install PySastrawi
```

### 1. Menjalankan Pengujian Otomatis (Kasus Uji M2 + Kasus Batas)
Jalankan perintah berikut dari direktori akar repositori:

```bash
python eval/run_m3_tests.py
```

Skrip ini mengeksekusi **8 kasus uji rancangan M2** (`data/test_cases_m2.json`) dan **3 kasus batas** (`EDGE-01`–`EDGE-03`), menampilkan status `BERHASIL`/`GAGAL` per kasus di terminal, serta memperbarui laporan singkat di `eval/hasil_uji_m3.md`.

### 2. Menjalankan Chatbot (CLI Interaktif)
```bash
python -m src.main
# atau
python src/main.py
```
Ketik pertanyaan akademik pada prompt `Mahasiswa >`, lalu ketik `keluar` atau `exit` untuk berhenti.

### 3. Menjalankan Satu Kueri Langsung
```bash
# Contoh In-Domain (R3 -> K-02)
python -m src.main -q "Berapa maksimal SKS yang bisa saya ambil kalau IPS semester lalu 3,2?"

# Contoh Ambigu / Guardrail (R1 -> MINTA_KLARIFIKASI)
python -m src.main -q "Syaratnya apa?"

# Contoh Out-of-Scope / Adaptive Refusal (R6 -> R7 -> TOLAK_ADAPTIF)
python -m src.main -q "Berapa harga makanan di kantin kampus hari ini?"
```
Parameter opsional yang didukung: `--tau 0.20` (ambang batas Cosine Similarity) dan `--top-k 3` (jumlah *chunk* teratas).

### Contoh Keluaran
```text
Kueri          : Berapa maksimal SKS yang bisa saya ambil kalau IPS semester lalu 3,2?
Aturan Aktif   : R3
Kategori       : K-02
Aksi           : RETRIEVE_TOP_K
Skor Maksimal  : 0.6836
Top-K Chunks   : PEDOMAN-IK-PASAL-14 (0.6836)
Jawaban        :
[Beban Studi Maksimal per Semester]
Mahasiswa dengan Indeks Prestasi Semester (IPS) >= 3,00 pada semester sebelumnya berhak mengambil beban studi maksimal hingga 24 SKS pada semester berjalan sesuai ketentuan KRS dan prasyarat mata kuliah.
Rujukan resmi: Buku Panduan Akademik Prodi Ilmu Komputer, Bab III Pasal 14 (ID: PEDOMAN-IK-PASAL-14)
```

## Ringkasan Hasil Uji Awal (M3)
- **Kasus Uji M2 (`data/test_cases_m2.json`):** 8/8 BERHASIL (100.0%)
- **Total (+ 3 Kasus Batas):** 11/11 BERHASIL (100.0%)
- **Rata-rata Latensi Lokal:** < 1 ms (jauh di bawah target M2 ≤ 1.500 ms)
- Laporan lengkap per kasus dan rencana integrasi komponen LLM menuju M4 tersedia pada [`eval/hasil_uji_m3.md`](eval/hasil_uji_m3.md).

## Struktur Repositori
```text
ChatBotRAG/
├── README.md                              # Dokumentasi proyek, cara menjalankan, dan status milestone
├── requirements.txt                       # Daftar dependensi Prototipe v1 (stdlib + opsional PySastrawi)
├── docs/                                  # Dokumen proposal M1 dan rancangan M2
│   ├── Tubes AI Chatbot Akademik milestone 1.pdf
│   └── milestone 2 Tubes AI.pdf
├── data/                                  # Korpus pedoman akademik terstruktur dan kasus uji awal
│   ├── chunks_akademik.json
│   └── test_cases_m2.json
├── src/                                   # Kode sumber Prototipe v1 (M3 — Teknik AI Inti)
│   ├── __init__.py
│   ├── preprocessing.py                   # Normalisasi, stopword removal, dan stemming bahasa Indonesia
│   ├── rules.py                           # Lapis 1 & Guardrail: Logika proposisional & forward chaining (R1–R7)
│   ├── retriever.py                       # Lapis 2: Indeks TF-IDF & Cosine Similarity (top-k)
│   ├── chatbot.py                         # Pipeline hibrida Lapis 1 + Lapis 2 + R7 Adaptive Refusal
│   └── main.py                            # Antarmuka CLI (interaktif & single-query)
└── eval/                                  # Pengujian otomatis dan laporan hasil uji
    ├── run_m3_tests.py                    # Skrip uji otomatis M3 (8 kasus M2 + 3 kasus batas)
    └── hasil_uji_m3.md                    # Laporan singkat hasil uji awal M3 & rencana LLM
```
