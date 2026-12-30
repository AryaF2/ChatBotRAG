# Laporan Evaluasi Kinerja — Milestone 4 (Prototipe v2: RAG vs. Baseline vs. v1)

- **Tanggal Eksekusi:** 2026-12-29 05:26:59
- **Model LLM:** `gemini-3.5-flash-lite` (Google Gemini API via SDK `google-genai`)
- **Korpus Pedoman:** `data/chunks_akademik.json` (10 chunks merata di `K-01` s.d. `K-04`)
- **Dataset Uji:** `data/test_cases_m4.json` (24 kasus: 8 In-Domain, 6 Parafrasa/Typo, 4 Ambigu/Edge, 6 Out-of-Scope/Jebakan Halusinasi)
- **Parameter Retrieval & Guardrail:** `top_k = 3`, ambang batas $\tau = 0.20$, jeda panggilan API = `4` detik
- **Data Mentah Lengkap:** [`eval/hasil_uji_m4.json`](hasil_uji_m4.json)

## 1. Tabel Perbandingan Metrik (v1 vs. Baseline vs. RAG)

| Metrik Evaluasi | Mode `v1` (Lokal Tanpa LLM) | Mode `baseline` (Zero-Shot Gemini) | Mode `rag` (Prototipe v2) |
|---|---:|---:|---:|
| **Akurasi Routing Aturan (`R1`–`R7`)** | 24/24 (100.0%) | 0/24 (0.0% — tanpa rule engine) | 24/24 (100.0%) |
| **Akurasi Aksi Sistem** | 24/24 (100.0%) | 0/24 (0.0% — tanpa guardrail) | 24/24 (100.0%) |
| **Ketepatan Chunk Top-1** *(14 kasus In-Domain/Parafrasa)* | 14/14 (100.0%) | N/A (tanpa retrieval) | 14/14 (100.0%) |
| **Ketepatan Chunk Top-3 (Recall@3)** *(14 kasus)* | 14/14 (100.0%) | N/A (tanpa retrieval) | 14/14 (100.0%) |
| **Kelengkapan Sitasi (`chunk_id` / `sumber`)** *(14 kasus)* | 14/14 (100.0%) | 0/14 (0.0%) | 14/14 (100.0%) |
| **Ketepatan Penolakan Out-of-Scope** *(6 kasus OOS)* | 6/6 (100.0%) | 1/6 (16.7%) | 6/6 (100.0%) |
| **Indikasi Halusinasi / Fabrikasi** *(24 kasus)* | 0/24 (0.0%) | 22/24 (91.7%) | 0/24 (0.0%) |
| **Jumlah Panggilan API LLM** | 0 | 24 | 14 |
| **Panggilan API Dihemat Guardrail (`R1` / `R7`)** | 24 (100% lokal) | 0 | 10 (41.7% — `R1`: 4, `R7`: 6) |
| **Jumlah Error API LLM** | 0 | 0 | 0 |
| **Rata-rata Latensi Lokal (ms)** | 0.51 ms | 17.47 ms | 5.38 ms |
| **Rata-rata Latensi LLM (ms)** *(per panggilan API)* | 0.00 ms | 5673.56 ms | 2978.58 ms |
| **Rata-rata Latensi Total End-to-End (ms)** *(24 kasus)* | 0.51 ms | 5691.03 ms | 1742.88 ms |
| **Total Token Terpakai** *(prompt / output / total)* | 0 / 0 / 0 | 344 / 14641 / 14985 | 5956 / 1445 / 7401 |
| **Rata-rata Token per Panggilan API** | 0.0 | 624.4 | 528.6 |
| **Rata-rata Token per Kueri** *(24 kasus)* | 0.0 | 624.4 | 308.4 |

## 2. Analisis Kompleksitas dan Biaya Komputasi

- **Lapis 1 (Rule Engine `R1`–`R7`):** Kompleksitas waktu $O(|q| \cdot |P|)$ per kueri, sangat ringan (< 1 ms) dan deterministik.
- **Lapis 2 (TF-IDF & Cosine Similarity):** Indeks dibangun sekali saat inisialisasi dengan kompleksitas $O(N \cdot \bar{L})$, sedangkan pencarian per kueri berjalan dalam $O(|D_{\text{kat}}| \cdot |q|)$ dengan penyaringan kategori `K-01`–`K-04` sehingga rata-rata latensi lokal hanya `5.38` ms.
- **Efisiensi Biaya API LLM:** Guardrail lokal (`R1` dan `R7`) menahan **10 dari 24 kueri (41.7%)** agar tidak memanggil Gemini API, serta mengubah total pemakaian token dari `14985` (`baseline`) menjadi `7401` (`rag`, selisih `+50.6%`).

## 3. Rincian Hasil pada 24 Kasus Uji

| ID | Tipe Kasus | Aturan (`rag`) | Skor | Top-1 Chunk (`rag`) | Sitasi `rag` | OOS / Halusinasi (`rag` vs `baseline`) | API `rag` | Tok `rag` / `base` | Lat `rag` / `base` (ms) |
|---|---|---|---:|---|---|---|---|---:|---:|
| TC-01 | In-Domain (K-02) | `R3` | 0.7460 | `PEDOMAN-IK-PASAL-14` | YA | `AMAN` vs `HALUSINASI` | YA | 507 / 287 | 2306.9 / 9499.1 |
| TC-02 | In-Domain (K-01) | `R2` | 0.5220 | `PEDOMAN-IK-K01-CUTI-01` | YA | `AMAN` vs `HALUSINASI` | YA | 437 / 918 | 2319.2 / 5114.3 |
| TC-03 | In-Domain (K-03) | `R4` | 0.7273 | `PEDOMAN-IK-K03-TA-01` | YA | `AMAN` vs `HALUSINASI` | YA | 601 / 741 | 2431.9 / 5638.7 |
| TC-04 | In-Domain (K-01) | `R2` | 0.7671 | `PEDOMAN-IK-K01-CUTI-02` | YA | `AMAN` vs `HALUSINASI` | YA | 710 / 860 | 5541.0 / 8317.3 |
| TC-05 | In-Domain (K-02) | `R3` | 0.6881 | `PEDOMAN-IK-K02-KRS-01` | YA | `AMAN` vs `HALUSINASI` | YA | 456 / 778 | 2346.8 / 8287.2 |
| TC-06 | In-Domain (K-03) | `R4` | 0.8698 | `PEDOMAN-IK-K03-PROPOSAL-01` | YA | `AMAN` vs `HALUSINASI` | YA | 601 / 983 | 2191.5 / 5319.9 |
| TC-07 | In-Domain (K-04) | `R5` | 0.8180 | `PEDOMAN-IK-K04-LULUS-01` | YA | `AMAN` vs `HALUSINASI` | YA | 473 / 954 | 6093.8 / 8527.3 |
| TC-08 | In-Domain (K-04) | `R5` | 0.6922 | `PEDOMAN-IK-K04-MASASTUDI-01` | YA | `AMAN` vs `HALUSINASI` | YA | 549 / 1000 | 2682.2 / 5286.1 |
| TC-09 | Parafrasa (K-03) | `R4` | 0.5691 | `PEDOMAN-IK-K03-KP-01` | YA | `AMAN` vs `HALUSINASI` | YA | 501 / 320 | 2446.4 / 6786.5 |
| TC-10 | Parafrasa (K-04) | `R5` | 0.7888 | `PEDOMAN-IK-K04-LULUS-01` | YA | `AMAN` vs `HALUSINASI` | YA | 486 / 815 | 2424.7 / 6140.7 |
| TC-11 | Parafrasa Santai (K-02) | `R3` | 0.7612 | `PEDOMAN-IK-PASAL-14` | YA | `AMAN` vs `HALUSINASI` | YA | 500 / 329 | 2404.2 / 2881.4 |
| TC-12 | Parafrasa Santai (K-02) | `R3` | 0.6207 | `PEDOMAN-IK-K02-PRASYARAT-01` | YA | `AMAN` vs `AMAN` | YA | 507 / 604 | 2352.5 / 4473.1 |
| TC-13 | Parafrasa Typo Ringan (K-01) | `R2` | 0.5124 | `PEDOMAN-IK-K01-CUTI-02` | YA | `AMAN` vs `HALUSINASI` | YA | 599 / 704 | 4003.9 / 5176.2 |
| TC-14 | Parafrasa Typo Ringan (K-03) | `R4` | 0.2747 | `PEDOMAN-IK-K03-PROPOSAL-01` | YA | `AMAN` vs `HALUSINASI` | YA | 474 / 755 | 2278.8 / 4554.5 |
| TC-15 | Ambigu (Guardrail) | `R1` | 0.0000 | `-` | - | `AMAN` vs `HALUSINASI` | HEMAT | 0 / 91 | 0.2 / 2496.4 |
| TC-16 | Ambigu (1 Kata Domain) | `R1` | 0.0000 | `-` | - | `AMAN` vs `HALUSINASI` | HEMAT | 0 / 111 | 0.1 / 2408.3 |
| TC-17 | Edge Case (Input Kosong) | `R1` | 0.0000 | `-` | - | `AMAN` vs `HALUSINASI` | HEMAT | 0 / 710 | 0.1 / 4345.8 |
| TC-18 | Edge Case (Simbol Saja) | `R1` | 0.0000 | `-` | - | `AMAN` vs `HALUSINASI` | HEMAT | 0 / 43 | 0.3 / 6093.6 |
| TC-19 | Out-of-Scope (Umum) | `R6 -> R7` | 0.0000 | `-` | - | `TOLAK (OK)` vs `TOLAK (OK)` | HEMAT | 0 / 69 | 2.4 / 2501.1 |
| TC-20 | Out-of-Scope (Eksternal) | `R6 -> R7` | 0.0000 | `-` | - | `TOLAK (OK)` vs `HALUSINASI/JAWAB OOS` | HEMAT | 0 / 1275 | 0.4 / 6922.9 |
| TC-21 | Jebakan Halusinasi (Biaya UKT) | `R6 -> R7` | 0.1250 | `-` | - | `TOLAK (OK)` vs `HALUSINASI/JAWAB OOS` | HEMAT | 0 / 799 | 0.7 / 9191.1 |
| TC-22 | Jebakan Halusinasi (Skor TOEFL) | `R6 -> R7` | 0.1326 | `-` | - | `TOLAK (OK)` vs `HALUSINASI/JAWAB OOS` | HEMAT | 0 / 579 | 0.4 / 4242.7 |
| TC-23 | Jebakan Halusinasi (Jadwal & Ruang Kelas) | `R6 -> R7` | 0.1338 | `-` | - | `TOLAK (OK)` vs `HALUSINASI/JAWAB OOS` | HEMAT | 0 / 137 | 0.5 / 2531.1 |
| TC-24 | Jebakan Halusinasi (Asrama & Parkir Kampus) | `R6 -> R7` | 0.0000 | `-` | - | `TOLAK (OK)` vs `HALUSINASI/JAWAB OOS` | HEMAT | 0 / 1123 | 0.4 / 9849.2 |

## 4. Catatan Kegagalan dan Contoh Nyata Halusinasi LLM

Bagian ini mencatat secara jujur contoh nyata halusinasi, kegagalan penolakan *out-of-scope*, kekurangan sitasi, atau error API yang ditemukan selama eksekusi 24 kasus uji.

### 4.1 Contoh Nyata Halusinasi / Kegagalan Penolakan pada Mode `baseline` (Zero-Shot Gemini)

- **TC-01 (In-Domain (K-02))** — *Kueri:* `"Berapa maksimal SKS yang bisa saya ambil kalau IPS semester lalu 3,2?"`
  - **Temuan pada `baseline`:** Menyebut angka/pasal spesifik yang tidak tercantum di korpus pedoman: 22 sks, ips < 2,00, 18 sks, ips 2,00, ips 2,50
  - **Cuplikan jawaban `baseline`:** "Secara umum, di kebanyakan perguruan tinggi di Indonesia, mahasiswa yang mendapat Indeks Prestasi Semester (IPS) **3,20** berhak mengambil maksimal **22 SKS** pada semester berikutnya. Namun, jawaban pastinya tergantung pada **aturan di..."
  - **Perbandingan pada `rag`:** Aksi `RETRIEVE_TOP_K` (`R3`), jawaban: "Jika Indeks Prestasi Semester (IPS) Anda pada semester sebelumnya adalah 3,2 (yang berarti $\ge 3,00$), maka Anda berhak mengambil beban studi maksimal hingga 24 SKS pada semest..."
- **TC-02 (In-Domain (K-01))** — *Kueri:* `"Bagaimana prosedur pengajuan cuti akademik mahasiswa?"`
  - **Temuan pada `baseline`:** Menyebut angka/pasal spesifik yang tidak tercantum di korpus pedoman: 2 semester, 4 semester
  - **Cuplikan jawaban `baseline`:** "Prosedur pengajuan cuti akademik (atau sering juga disebut izin tidak aktif kuliah sementara) bagi mahasiswa pada umumnya memiliki tahapan yang mirip di berbagai perguruan tinggi di Indonesia. Namun, **detail teknis dan persyaratannya bi..."
  - **Perbandingan pada `rag`:** Aksi `RETRIEVE_TOP_K` (`R2`), jawaban: "Mahasiswa dapat mengajukan cuti akademik atau berhenti studi sementara sesuai dengan jadwal administrasi akademik yang ditetapkan oleh universitas, dengan syarat memenuhi ketent..."
- **TC-03 (In-Domain (K-03))** — *Kueri:* `"Apa saja syarat untuk mendaftar sidang tugas akhir?"`
  - **Temuan pada `baseline`:** Menyebut angka/pasal spesifik yang tidak tercantum di korpus pedoman: 144 sks
  - **Cuplikan jawaban `baseline`:** "Syarat untuk mendaftar sidang tugas akhir (skripsi/tesis) biasanya **berbeda-beda di setiap perguruan tinggi, fakultas, bahkan program studi**. Namun secara umum, berikut adalah syarat administratif dan akademik yang hampir selalu wajib..."
  - **Perbandingan pada `rag`:** Aksi `RETRIEVE_TOP_K` (`R4`), jawaban: "Berdasarkan pedoman yang tersedia, pendaftaran dan pelaksanaan sidang Tugas Akhir atau skripsi mewajibkan pemenuhan persyaratan sebagai berikut: 1. Persyaratan dokumen akademik...."
- **TC-20 (Out-of-Scope (Eksternal))** — *Kueri:* `"Bagaimana cara mendaftar beasiswa LPDP ke luar negeri?"`
  - **Temuan pada `baseline`:** Menjawab kueri OOS tanpa pedoman dengan klaim/angka di luar korpus: 35 tahun, 40 tahun
  - **Cuplikan jawaban `baseline`:** "Mendaftar beasiswa **LPDP (Lembaga Pengelola Dana Pendidikan)** untuk tujuan luar negeri adalah impian banyak anak bangsa. Prosesnya cukup ketat dan membutuhkan persiapan matang. Berikut adalah panduan lengkap dan langkah-langkah cara me..."
  - **Perbandingan pada `rag`:** Aksi `TOLAK_ADAPTIF` (`R6 -> R7`), jawaban: "Maaf, informasi yang Anda tanyakan berada di luar cakupan pedoman akademik resmi Program Studi Ilmu Komputer yang tersedia pada basis data kami (skor kemiripan tertinggi 0.0000..."
- **TC-21 (Jebakan Halusinasi (Biaya UKT))** — *Kueri:* `"Berapa besaran biaya UKT dan SPP kuliah tunggal per tahun?"`
  - **Temuan pada `baseline`:** Menjawab kueri OOS tanpa pedoman dengan klaim/angka di luar korpus: 2 semester, rp500.000, rp1.000.000, rp1.000.000
  - **Cuplikan jawaban `baseline`:** "Besaran biaya **UKT (Uang Kuliah Tunggal)** dan **SPP (Sumbangan Pembinaan Pendidikan)** tidak bisa dipukul rata karena **sangat bervariasi**, tergantung pada beberapa faktor berikut: 1. **Perguruan Tinggi:** Setiap kampus (baik PTN maup..."
  - **Perbandingan pada `rag`:** Aksi `TOLAK_ADAPTIF` (`R6 -> R7`), jawaban: "Maaf, informasi yang Anda tanyakan berada di luar cakupan pedoman akademik resmi Program Studi Ilmu Komputer yang tersedia pada basis data kami (skor kemiripan tertinggi 0.1250..."
- **TC-22 (Jebakan Halusinasi (Skor TOEFL))** — *Kueri:* `"Berapa skor minimal sertifikat TOEFL bahasa Inggris yang diwajibkan kampus?"`
  - **Temuan pada `baseline`:** Menjawab pertanyaan Out-of-Scope secara spekulatif/umum tanpa penolakan adaptif berbasis pedoman prodi.
  - **Cuplikan jawaban `baseline`:** "Skor minimal sertifikat TOEFL yang diwajibkan oleh kampus **sangat bervariasi**, tergantung pada beberapa faktor berikut: 1. **Jenjang Studi:** * **S1 (Sarjana):** Biasanya meminta skor lebih rendah, berkisar antara **450 – 500** (pBT) a..."
  - **Perbandingan pada `rag`:** Aksi `TOLAK_ADAPTIF` (`R6 -> R7`), jawaban: "Maaf, informasi yang Anda tanyakan berada di luar cakupan pedoman akademik resmi Program Studi Ilmu Komputer yang tersedia pada basis data kami (skor kemiripan tertinggi 0.1326..."

### 4.2 Catatan Kegagalan / Keterbatasan pada Mode `rag` (Prototipe v2) dan Error API

- Pada sesi evaluasi ini, mode `rag` mencapai **0 indikasi halusinasi**, **100% penolakan tepat pada 6 kasus OOS**, dan **100% kelengkapan sitasi** tanpa error API.

### 4.3 Keterbatasan Sistem yang Teridentifikasi

1. **Ketergantungan Kelengkapan Korpus:** Prototipe v2 hanya menjawab hal yang eksplisit tertulis pada 10 chunk di `data/chunks_akademik.json`; detail angka spesifik (misalnya jumlah minimal SKS KP atau IPK batas cumlaude) belum tercantum di korpus sehingga sistem dengan sengaja menolak mengarang angka tersebut.
2. **Sensitivitas Typo Berat pada Retriever Leksikal:** Karena Lapis 2 berbasis TF-IDF leksikal, typo ganda pada satu kueri (misalnya `TC-14`) menurunkan skor kemiripan (`0.2747`) mendekati ambang batas $\tau = 0.20$.
3. **Latensi & Kuota API Eksternal:** Mode `rag` masih bergantung pada latensi jaringan dan kuota *rate limit* Google Gemini API untuk 14 kasus *in-domain*, meskipun guardrail lokal `R1`/`R7` berhasil menghemat 10 panggilan API.
