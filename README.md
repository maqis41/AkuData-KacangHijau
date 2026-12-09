# Proyek Akhir Workshop Akuisisi Data — Kelompok 01 (`proyek_kel1-17_15_06`)

**Topik 3:** Citra — Filter, Threshold, dan Penghitungan Objek  
**Studi Kasus B:** Penghitungan Biji Kacang Hijau yang Saling Bersentuhan  
**Repositori GitHub:** https://github.com/maqis41/AkuData-KacangHijau

## Anggota Kelompok 01
- **Dary Aulia Fauzan** (`2423600006`)
- **Luitsa Fajarini** (`2423600015`)
- **Ahmad Mahdi Assalam** (`2423600017`)

---

## Pertanyaan Eksplorasi
1. Dapatkah erosi memisahkan objek yang saling bersentuhan, dan berapa selisih error hitung dengan dan tanpa erosi?
2. Pada ukuran kernel erosi dan iterasi berapa error hitung paling kecil sebelum objek kecil ikut hilang?

---

## Struktur Folder Proyek

```text
proyek_kel1-17_15_06/
├── README.md                  # Panduan instalasi, struktur, dan cara menjalankan program
├── requirements.txt           # Daftar library Python wajib
├── config.json                # Seluruh parameter pipeline (dibaca otomatis oleh program)
├── main.py                    # Entry point 1-perintah (memanggil kode/main.py)
├── laporan.pdf                # Laporan akhir proyek (sesuai Outline Proyek Akhir)
├── data_mentah/
│   ├── images/                # 47 foto uji valid (foto_01.jpg - foto_47.jpg, 2,25 MB)
│   ├── rejected/              # 3 foto ditolak (<10 biji)
│   ├── jumlah_manual.csv      # Hitungan manual 47 foto sebagai acuan evaluasi
│   └── log_validasi_dataset.csv # Log pemeriksaan seluruh 50 foto (47 lolos, 3 ditolak)
├── data_olahan/               # 9 file CSV hasil pembersihan & analisis eksperimen
├── kode/
│   ├── main.py                # Skrip utama 5 tahap (dapat dijalankan langsung)
│   ├── src/                   # Modul terpisah: config, io_validation, processing, analysis, visualization
│   └── tools/                 # Alat bantu verifikasi anotasi foto baru
└── hasil/
    ├── grafik/                # Diagram alur 5 tahap + 10 grafik evaluasi (siap cetak A4)
    ├── tahapan/               # 12 gambar tahapan (grayscale, Otsu, fill holes, erosi)
    ├── anotasi/               # 47 gambar hasil beranotasi Hybrid lengkap tag klaster (xK)
    └── pipeline.log           # Log eksekusi pipeline
```

---

## Kebutuhan Sistem & Cara Menjalankan

- **Versi Python:** Python `3.10+` (diuji pada Python `3.11`/`3.12`)
- **Library Wajib:** `numpy`, `pandas`, `scipy`, `matplotlib`, `Pillow`, `opencv-python` *(tanpa `cv2.HoughCircles` dan tanpa model ML/AI)*

Jalankan dari root folder `proyek_kel1-17_15_06/`:

```bash
pip install -r requirements.txt
python main.py
```

Atau jalankan langsung skrip di dalam folder `kode/`:

```bash
python kode/main.py
```

Untuk menyesuaikan parameter (misal `min_area`, `area_merge_ratio`, atau `preferred_kernel`), cukup ubah nilai di `config.json` lalu jalankan ulang `python main.py`.

---

## Ringkasan Hasil Utama (`N = 47` Foto, Kernel Seragam `5×5`)

| Cakupan Dataset | Tanpa Erosi (`K=0`) | Erosi Optimal (`5×5 It=7`) | Estimasi Luas (`>1,5×` Median) | Hybrid (`5×5 It=1` + Luas) |
|---|---:|---:|---:|---:|
| Batch 1 (`27` foto, klaster rapat) | `10,37` | `6,89` (`-33,6%`) | `2,04` (`-80,4%`) | **`1,93`** (`-81,4%`) |
| Batch 2 (`20` foto, *flash* HP) | `2,30` | `0,85` (`-63,0%`) | **`0,35`** (`-84,8%`) | `0,60` (`-73,9%`) |
| **Gabungan (`47` foto)** | **`6,94`** | **`4,32`** (`-37,7%`) | **`1,32`** (`-81,0%`) | **`1,36`** (`-80,4%`) |
