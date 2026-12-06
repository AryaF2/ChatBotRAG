# Chatbot FAQ Akademik Program Studi

Proyek Mini Mata Kuliah **Kecerdasan Artifisial (52336)** — Semester Ganjil 2026/2027  
Program Studi Ilmu Komputer, Fakultas Sains dan Ilmu Komputer, Universitas Pertamina  
Dosen Pengampu: Ade Irawan, Ph.D.

## Gambaran Umum
Sistem ini dirancang sebagai agen cerdas tanya jawab FAQ akademik program studi dengan pendekatan hibrida dua lapis: **basis pengetahuan aturan (rule-based)** dan **pencarian dokumen sederhana** pada korpus pedoman akademik, yang dipadukan dengan **komponen LLM (RAG sederhana)** agar jawaban tetap faktual, disertai rujukan bagian/pasal, serta memiliki mekanisme klarifikasi atau penolakan adaptif saat informasi tidak tersedia.

## Anggota Kelompok & Pembagian Peran
- **Arya Faqih Dwi Chandra (105225017)** — Project Lead & Ethics / Documentation
- **Rizqy Hergiansyah (105224010)** — Algorithm Engineer (Rule Engine & Document Retrieval)
- **Ataqah Ramadhan WP (105224022)** — LLM Engineer & Data / Evaluation

## Status Milestone
- **M1 (Proposal & Pemodelan Masalah):** Penyusunan proposal, perumusan PEAS dan karakteristik lingkungan, rancangan awal representasi pengetahuan dua lapis, pembagian peran, dan inisialisasi repositori.
- **M2 (Rancangan Solusi & Data):** Diagram arsitektur, pemilihan/justifikasi teknik inti, skema aturan/pencarian dokumen, korpus awal, dan rencana metrik/baseline.
- **M3 (Prototipe v1 — Teknik Inti):** Implementasi basis aturan dan pencarian dokumen sederhana beserta skenario uji awal.
- **M4 (Prototipe v2 — Integrasi LLM & Evaluasi Kinerja):** Integrasi RAG sederhana, dokumentasi prompt, evaluasi kinerja (≥ 20 kasus uji vs. baseline), dan analisis kegagalan/halusinasi.
- **M5 (Evaluasi Etika & Finalisasi):** Evaluasi etika (≥ 3 kriteria, termasuk halusinasi dan akurasi informasi), laporan akhir, slide, dan rilis `v1.0`.

## Struktur Repositori
- `docs/` — Dokumen proposal M1, rancangan M2, evaluasi etika, dan laporan akhir.
- `data/` — Korpus pedoman akademik/kurikulum dan himpunan kasus uji FAQ.
- `src/` — Kode sumber basis aturan, pencarian dokumen sederhana, dan integrasi LLM/RAG.
- `eval/` — Skrip pengujian, metrik evaluasi, perbandingan baseline, dan rekap uji etika.

## Cara Menjalankan (Akan Dilengkapi pada M2–M3)
Petunjuk instalasi dependensi, menjalankan prototipe, serta contoh masukan dan keluaran akan ditambahkan seiring berjalannya implementasi prototipe.
