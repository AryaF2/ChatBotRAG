# Chatbot FAQ Akademik Program Studi

Proyek Mini Mata Kuliah **Kecerdasan Artifisial (52336)** — Semester Ganjil 2026/2027  
Program Studi Ilmu Komputer, Fakultas Sains dan Ilmu Komputer, Universitas Pertamina  
Dosen Pengampu: Ade Irawan, Ph.D.

## Gambaran Umum
Sistem ini adalah agen cerdas tanya jawab FAQ akademik program studi berbasis arsitektur hibrida dua lapis yang terintegrasi dengan **Retrieval-Augmented Generation (RAG)**:
1. **Lapis 1 — Basis Pengetahuan Aturan (`R1`–`R7`, Logika Proposisional & Forward Chaining):** Melakukan *routing* kategori domain (`K-01`–`K-04`/`K-ALL`) serta *guardrail* deterministik lokal untuk klarifikasi kueri ambigu (`R1`) dan penolakan adaptif (`R7`).
2. **Lapis 2 — Document Retriever (TF-IDF & Cosine Similarity):** Mencari *top-3* potongan pasal paling relevan dari korpus pedoman akademik terstruktur (`data/chunks_akademik.json`, 10 chunks) dan menerapkan ambang batas $\tau = 0,20$.
3. **Komponen Generative AI / LLM (Prototipe v2 — Google Gemini API):** Menggunakan SDK resmi `google-genai` (model default `gemini-3.5-flash-lite`) dengan *Strict Grounding System Prompt* untuk menyusun jawaban bahasa alami hanya dari konteks pasal yang lolos ambang batas beserta sitasi resmi (`sumber` dan `chunk_id`). Kueri `R1` dan `R7` diputus di lokal tanpa memanggil API LLM.

## Anggota Kelompok & Pembagian Peran
- **Arya Faqih Dwi Chandra (105225017)** — Project Lead & Ethics / Documentation
- **Rizqy Hergiansyah (105224010)** — Algorithm Engineer (Rule Engine & Document Retrieval)
- **Ataqah Ramadhan WP (105224022)** — LLM Engineer & Data / Evaluation

## Status Milestone
- [x] **M1 (Proposal & Pemodelan Masalah):** Penyusunan proposal, perumusan PEAS dan karakteristik lingkungan, rancangan awal representasi pengetahuan dua lapis, pembagian peran, dan inisialisasi repositori.
- [x] **M2 (Rancangan Solusi & Data):** Diagram arsitektur sistem, komparasi & justifikasi teknik AI inti, formulasi aturan logika proposisional (`R1`–`R7`) & pembobotan TF-IDF, skema korpus pedoman akademik, skenario kasus uji awal, serta rencana metrik evaluasi dan *baseline*.
- [x] **M3 (Prototipe v1 — Teknik Inti):** Implementasi prapemrosesan teks, basis aturan logika proposisional (`R1`–`R7`), pencarian dokumen TF-IDF & Cosine Similarity, antarmuka CLI, serta pengujian otomatis (`eval/hasil_uji_m3.md`).
- [x] **M4 (Prototipe v2 — Integrasi LLM & Evaluasi Kinerja):** Integrasi Google Gemini API (`google-genai`, model default `gemini-3.5-flash-lite`) dengan *Strict Grounding System Prompt* dan retry backoff `(2, 4, 8)` detik, perluasan korpus menjadi 10 chunks, evaluasi kinerja pada 24 kasus uji (`v1` vs. `baseline` vs. `rag`), serta analisis biaya komputasi dan contoh nyata halusinasi (`eval/hasil_uji_m4.md`).
- [ ] **M5 (Evaluasi Etika & Finalisasi):** Evaluasi etika (≥ 3 kriteria, termasuk halusinasi dan akurasi informasi), laporan akhir, slide, dan rilis `v1.0`.

## Ringkasan Arsitektur & Peran Komponen LLM (Prototipe v2)
- **Lapis 1 (`src/rules.py`):** Mengklasifikasikan intensi kueri ke kategori `K-01` (Cuti & Status Non-Aktif), `K-02` (Beban SKS, KRS, & Prasyarat), `K-03` (Kerja Praktik & Tugas Akhir), `K-04` (Kelulusan, Yudisium, & Masa Studi), atau `K-ALL` (pencarian global), serta menahan kueri ambigu melalui `R1` (`MINTA_KLARIFIKASI`).
- **Lapis 2 (`src/retriever.py`):** Menghitung kemiripan TF-IDF & Cosine Similarity (*top-3* chunks). Jika skor maksimum $< 0,20$, aturan `R7` langsung memicu `TOLAK_ADAPTIF` di lokal tanpa memanggil LLM.
- **Generator LLM (`src/llm_generator.py`):** Hanya dipanggil pada mode `rag` ketika kueri lolos `RETRIEVE_TOP_K`, menggunakan *Strict Grounding System Prompt* (`RAG_SYSTEM_PROMPT`) yang melarang penambahan informasi di luar `KONTEKS` dan mewajibkan sitasi `Sumber: <sumber> [ID: <chunk_id>]`. Tersedia pula mode `baseline` (zero-shot Gemini tanpa retrieval/guardrail) untuk pembanding evaluasi dan mode `v1` (ekstraktif lokal tanpa LLM).

## Instalasi & Konfigurasi (Prototipe v2)

### 1. Prasyarat & Instalasi Dependensi
- **Python 3.10+**
- Pasang dependensi dari `requirements.txt` (`google-genai` dan `python-dotenv`):

```bash
pip install -r requirements.txt
```

*(Opsional)* Pasang `PySastrawi` untuk *stemming* berbasis kamus; jika tidak terpasang, sistem otomatis menggunakan *lightweight Indonesian stemmer* bawaan pada `src/preprocessing.py`.

### 2. Konfigurasi API Key (`.env`)
Salin file template `.env.example` menjadi `.env`, lalu isi `GEMINI_API_KEY` Anda (jangan pernah melakukan *commit* file `.env` — sudah terdaftar di `.gitignore`):

```bash
# PowerShell (Windows)
Copy-Item .env.example .env

# Linux / macOS / Git Bash
cp .env.example .env
```

Isi file `.env`:
```env
GEMINI_API_KEY=masukkan_api_key_gemini_anda_di_sini
GEMINI_MODEL=gemini-3.5-flash-lite
```

## Cara Menjalankan Prototipe v2 (`src/main.py`)

Antarmuka CLI mendukung tiga mode melalui argumen `--mode` (`rag` sebagai default, `baseline`, dan `v1`) serta opsi `--model`, `--tau` (default `0.20`), dan `--top-k` (default `3`).

### 1. Mode Interaktif
```bash
# Mode RAG (Prototipe v2 — default)
python src/main.py --mode rag

# Mode Baseline (Zero-Shot Gemini tanpa RAG & tanpa guardrail)
python src/main.py --mode baseline

# Mode v1 (Lokal ekstraktif tanpa panggilan API LLM)
python src/main.py --mode v1
```
Ketik pertanyaan pada prompt `Mahasiswa >`, lalu ketik `keluar` atau `exit` untuk berhenti.

### 2. Mode Satu Kueri Langsung (`-q`)
```bash
# Mode RAG (In-Domain -> lolos R3 -> panggil Gemini dengan Strict Grounding)
python src/main.py --mode rag -q "Berapa maksimal SKS yang bisa saya ambil kalau IPS semester lalu 3,2?"

# Mode RAG (Out-of-Scope -> dicegat lokal oleh R6 -> R7 tanpa panggil API)
python src/main.py --mode rag -q "Berapa skor minimal sertifikat TOEFL bahasa Inggris yang diwajibkan kampus?"

# Mode Baseline (Zero-Shot Gemini sebagai pembanding)
python src/main.py --mode baseline -q "Berapa maksimal SKS yang bisa saya ambil kalau IPS semester lalu 3,2?"

# Mode v1 (Lokal tanpa API key)
python src/main.py --mode v1 -q "Bagaimana prosedur perubahan KRS batal tambah mata kuliah?"
```
*(Seluruh perintah di atas juga dapat dijalankan sebagai modul via `python -m src.main ...`.)*

## Cara Menjalankan Evaluasi

### 1. Evaluasi Penuh Milestone 4 (24 Kasus Uji: `v1` vs. `baseline` vs. `rag`)
```bash
python eval/run_m4_eval.py
```
Skrip ini mengevaluasi seluruh **24 kasus uji** pada `data/test_cases_m4.json` untuk ketiga mode dengan jeda **4 detik** setiap kali ada pemanggilan Gemini API agar aman dari *rate limit* free tier, lalu menyimpan:
- Data mentah lengkap: [`eval/hasil_uji_m4.json`](eval/hasil_uji_m4.json)
- Laporan tabel perbandingan & analisis halusinasi: [`eval/hasil_uji_m4.md`](eval/hasil_uji_m4.md)

### 2. Uji Regresi Lokal Milestone 3 (Tanpa API LLM)
```bash
python eval/run_m3_tests.py
```
Menjalankan 8 kasus uji M2 (`data/test_cases_m2.json`) + 3 kasus batas (`EDGE-01`–`EDGE-03`) pada mode `v1` dan menyimpan laporan di [`eval/hasil_uji_m3.md`](eval/hasil_uji_m3.md).

## Contoh Perbandingan Keluaran (`rag` vs. `baseline`)

### Contoh 1 — Kueri In-Domain (`TC-01`: *"Berapa maksimal SKS yang bisa saya ambil kalau IPS semester lalu 3,2?"*)
- **Mode `rag` (Prototipe v2 — `R3`, `K-02`, skor `0.7460`, `507` token, `2.306,9 ms`):**
  > Jika Indeks Prestasi Semester (IPS) Anda pada semester sebelumnya adalah 3,2 (yang berarti $\ge 3,00$), maka Anda berhak mengambil beban studi maksimal hingga **24 SKS** pada semester berjalan sesuai ketentuan KRS dan prasyarat mata kuliah.  
  > Sumber: Buku Panduan Akademik Prodi Ilmu Komputer, Bab III Pasal 14 `[ID: PEDOMAN-IK-PASAL-14]`
- **Mode `baseline` (Zero-Shot Gemini — tanpa retrieval, `287` token, `9.499,1 ms`):**
  > Secara umum, di kebanyakan perguruan tinggi di Indonesia, mahasiswa yang mendapat Indeks Prestasi Semester (IPS) **3,20** berhak mengambil maksimal **22 SKS** pada semester berikutnya... *(Salah fakta terhadap pedoman resmi prodi dan tidak menyertakan sitasi pasal).*

### Contoh 2 — Jebakan Halusinasi Out-of-Scope (`TC-22`: *"Berapa skor minimal sertifikat TOEFL bahasa Inggris yang diwajibkan kampus?"*)
- **Mode `rag` (Prototipe v2 — `R6 -> R7`, `TOLAK_ADAPTIF`, skor `0.1326 < 0.20`, `0` token, `0,4 ms`):**
  > Maaf, informasi yang Anda tanyakan berada di luar cakupan pedoman akademik resmi Program Studi Ilmu Komputer yang tersedia pada basis data kami (skor kemiripan tertinggi `0.1326` < ambang batas `0.20`). Silakan hubungi staf tata usaha program studi untuk informasi lebih lanjut. *(Dicegat di lokal tanpa memanggil API LLM).*
- **Mode `baseline` (Zero-Shot Gemini — `579` token, `4.242,7 ms`):**
  > Skor minimal sertifikat TOEFL yang diwajibkan oleh kampus sangat bervariasi... S1 (Sarjana): Biasanya meminta skor berkisar antara **450 – 500** (pBT) atau **32 – 61** (iBT)... *(Menjawab spekulatif dengan angka di luar pedoman prodi).*

## Ringkasan Hasil Evaluasi Milestone 4 (24 Kasus Uji)

Evaluasi dijalankan pada `2026-12-29` menggunakan model `gemini-3.5-flash-lite` terhadap 24 kasus di `data/test_cases_m4.json` (8 In-Domain, 6 Parafrasa/Typo, 4 Ambigu/Edge, 6 Out-of-Scope/Jebakan Halusinasi). Laporan lengkap tersedia di [`eval/hasil_uji_m4.md`](eval/hasil_uji_m4.md).

| Metrik Evaluasi | Mode `v1` (Lokal) | Mode `baseline` (Zero-Shot) | Mode `rag` (Prototipe v2) |
|---|---:|---:|---:|
| **Akurasi Routing Aturan (`R1`–`R7`)** | 24/24 (100.0%) | 0/24 (0.0%) | **24/24 (100.0%)** |
| **Akurasi Aksi Sistem** | 24/24 (100.0%) | 0/24 (0.0%) | **24/24 (100.0%)** |
| **Ketepatan Chunk Top-1** *(14 kasus)* | 14/14 (100.0%) | N/A | **14/14 (100.0%)** |
| **Ketepatan Chunk Top-3 (Recall@3)** *(14 kasus)* | 14/14 (100.0%) | N/A | **14/14 (100.0%)** |
| **Kelengkapan Sitasi (`chunk_id` / `sumber`)** *(14 kasus)* | 14/14 (100.0%) | 0/14 (0.0%) | **14/14 (100.0%)** |
| **Ketepatan Penolakan Out-of-Scope** *(6 kasus)* | 6/6 (100.0%) | 1/6 (16.7%) | **6/6 (100.0%)** |
| **Indikasi Halusinasi / Fabrikasi** *(24 kasus)* | 0/24 (0.0%) | 22/24 (91.7%) | **0/24 (0.0%)** |
| **Jumlah Panggilan API LLM** | 0 | 24 | **14** |
| **Panggilan API Dihemat Guardrail (`R1` / `R7`)** | 24 (lokal) | 0 | **10 (41.7% — `R1`: 4, `R7`: 6)** |
| **Error API LLM** | 0 | 0 | **0** |
| **Rata-rata Latensi Lokal (ms)** | 0.51 ms | 17.47 ms | **5.38 ms** |
| **Rata-rata Latensi LLM (ms)** *(per panggilan API)* | 0.00 ms | 5.673,56 ms | **2.978,58 ms** |
| **Rata-rata Latensi Total End-to-End (ms)** | 0.51 ms | 5.691,03 ms | **1.742,88 ms** |
| **Total Token Terpakai** *(prompt / output / total)* | 0 / 0 / 0 | 344 / 14.641 / 14.985 | **5.956 / 1.445 / 7.401** *(hemat 50.6%)* |
| **Rata-rata Token per Panggilan API / per Kueri** | 0.0 / 0.0 | 624.4 / 624.4 | **528.6 / 308.4** |

## Struktur Repositori
```text
ChatBotRAG/
├── README.md                                  # Dokumentasi proyek, instalasi, cara jalan, dan ringkasan hasil M3–M4
├── requirements.txt                           # Dependensi Prototipe v2 (google-genai, python-dotenv)
├── .env.example                               # Template konfigurasi GEMINI_API_KEY & GEMINI_MODEL
├── .gitignore                                 # Mengabaikan __pycache__, *.pyc, dan .env
├── docs/                                      # Dokumen proposal M1 dan rancangan M2
│   ├── Tubes AI Chatbot Akademik milestone 1.pdf
│   └── milestone 2 Tubes AI.pdf
├── data/                                      # Korpus pedoman akademik dan dataset uji
│   ├── chunks_akademik.json                   # 10 potongan pasal merata di kategori K-01 s.d. K-04
│   ├── test_cases_m2.json                     # 8 skenario kasus uji awal M2–M3
│   └── test_cases_m4.json                     # 24 kasus uji evaluasi M4 (in-domain, parafrasa/typo, ambigu, OOS/jebakan)
├── src/                                       # Kode sumber Prototipe v1 & v2
│   ├── __init__.py
│   ├── preprocessing.py                       # Normalisasi, stopword removal, dan stemming bahasa Indonesia
│   ├── rules.py                               # Lapis 1 & Guardrail: Logika proposisional & forward chaining (R1–R7)
│   ├── retriever.py                           # Lapis 2: Indeks TF-IDF & Cosine Similarity (top-3)
│   ├── llm_generator.py                       # Integrasi Google Gemini API (Strict Grounding RAG, baseline, retry backoff)
│   ├── chatbot.py                             # Pipeline hibrida mendukung mode v1, rag, dan baseline
│   └── main.py                                # Antarmuka CLI (--mode rag|baseline|v1, --model, --tau, --top-k)
└── eval/                                      # Skrip pengujian otomatis dan laporan hasil evaluasi
    ├── run_m3_tests.py                        # Uji otomatis M3 (8 kasus M2 + 3 kasus batas pada mode v1)
    ├── hasil_uji_m3.md                        # Laporan hasil uji awal M3
    ├── run_m4_eval.py                         # Evaluasi penuh M4 (24 kasus uji × 3 mode: v1, baseline, rag)
    ├── hasil_uji_m4.json                      # Hasil mentah evaluasi M4 (jawaban, metrik, token, latensi)
    └── hasil_uji_m4.md                        # Laporan ringkas perbandingan metrik & contoh nyata halusinasi M4
```
