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
- [ ] **M3 (Prototipe v1 — Teknik Inti):** Implementasi basis aturan dan pencarian dokumen sederhana beserta catatan hasil uji awal.
- [ ] **M4 (Prototipe v2 — Integrasi LLM & Evaluasi Kinerja):** Integrasi RAG sederhana, dokumentasi prompt, evaluasi kinerja (≥ 20 kasus uji vs. *baseline*), dan analisis kegagalan/halusinasi.
- [ ] **M5 (Evaluasi Etika & Finalisasi):** Evaluasi etika (≥ 3 kriteria, termasuk halusinasi dan akurasi informasi), laporan akhir, slide, dan rilis `v1.0`.

## Ringkasan Rancangan Sistem (M2)
- **Lapis 1 — Basis Pengetahuan Aturan (Logika Proposisional):** Mengklasifikasikan intensi kueri ke kategori domain (`K-01` Administrasi Cuti, `K-02` Beban Studi & KRS, `K-03` KP & Tugas Akhir, `K-04` Kelulusan & Yudisium, `K-ALL` Pencarian Umum) serta menangani kueri ambigu melalui aturan klarifikasi (`R1`).
- **Lapis 2 — Document Retriever (TF-IDF & Cosine Similarity):** Mencari potongan pasal pedoman teratas (*top-3*) dan menerapkan ambang batas kemiripan ($\tau = 0,20$) untuk memicu penolakan adaptif (`R7`) pada pertanyaan di luar cakupan pedoman.
- **Komponen Generative AI / LLM (Rencana M4):** Menyusun jawaban bahasa alami secara ketat berdasarkan potongan pasal yang lolos ambang batas beserta sitasi resminya.

## Struktur Repositori
```text
ChatBotRAG/
├── README.md                 # Dokumentasi proyek, ringkasan rancangan, dan status milestone
├── docs/                     # Dokumen proposal M1 dan dokumen rancangan M2
│   ├── proposal_m1.pdf
│   └── rancangan_m2.pdf
├── data/                     # Korpus pedoman akademik terstruktur dan skenario kasus uji awal
│   ├── chunks_akademik.json
│   └── test_cases_m2.json
├── src/                      # Kode sumber teknik AI inti dan integrasi RAG (disiapkan pada M3–M4)
└── eval/                     # Skrip pengujian, metrik evaluasi, baseline, dan uji etika (disiapkan pada M4–M5)
