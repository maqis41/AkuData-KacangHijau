# Penghitungan Biji Kacang Hijau (Workshop Akuisisi Data)

Repositori ini berisi proyek akhir mata kuliah Workshop Akuisisi Data (Topik 3 - Studi Kasus B: objek yang saling bersentuhan). Program dibuat untuk menghitung jumlah biji kacang hijau dari 47 foto kamera HP di atas kertas HVS putih, sekaligus menguji ketahanan filter mean, Gaussian, dan median saat foto diberi noise buatan.

Semua proses memakai pengolahan citra dasar dengan NumPy, SciPy (`ndimage`), dan OpenCV tanpa model AI maupun `cv2.HoughCircles`.

## Kelompok 01
- Dary Aulia Fauzan (2423600006)
- Luitsa Fajarini (2423600015)
- Ahmad Mahdi Assalam (2423600017)

## Pertanyaan yang Dijawab di Proyek Ini
1. Dapatkah erosi memisahkan biji yang saling menempel, dan berapa selisih error hitung dengan dan tanpa erosi?
2. Pada ukuran kernel erosi dan iterasi berapa error hitung paling kecil sebelum biji yang kecil ikut hilang?

## Cara Menjalankan Program

Kebutuhan: Python 3.10 ke atas dengan library di `requirements.txt` (`numpy`, `pandas`, `scipy`, `matplotlib`, `Pillow`, `opencv-python`).

Install library lalu jalankan program dari folder proyek ini:

```bash
pip install -r requirements.txt
python main.py
```

Bisa juga langsung menjalankan:

```bash
python kode/main.py
```

Kalau mau mengubah pengaturan (seperti ukuran kernel, `min_area`, atau rasio estimasi luas), cukup edit file `config.json` lalu jalankan ulang perintah di atas.

## Isi Folder

```text
.
├── README.md            # penjelasan singkat proyek dan cara menjalankan
├── requirements.txt     # daftar library Python yang dipakai
├── config.json          # pengaturan parameter program
├── main.py              # skrip untuk menjalankan program dari folder utama
├── laporan.pdf          # laporan akhir proyek
├── data_mentah/         # 47 foto asli (2,25 MB), 3 foto ditolak (<10 biji), dan CSV hitungan manual
├── data_olahan/         # 9 file CSV hasil pengujian dan rekap error
├── kode/                # kode utama (main.py), modul fungsi (src/), dan alat cek foto (tools/)
└── hasil/               # grafik analisis, gambar tahapan, 47 gambar beranotasi, dan log proses
```

## Ringkasan Hasil (47 Foto, Kernel Erosi 5x5)

Angka di bawah ini adalah rata-rata selisih hitung (MAE) dibandingkan hitungan manual:

| Kelompok Foto | Tanpa Erosi | Erosi 5x5 (It=7) | Estimasi Luas | Hybrid (5x5 It=1 + Luas) |
|---|---:|---:|---:|---:|
| Batch 1 (27 foto, banyak menempel) | 10,37 | 6,89 (-33,6%) | 2,04 (-80,4%) | 1,93 (-81,4%) |
| Batch 2 (20 foto, pakai flash HP) | 2,30 | 0,85 (-63,0%) | 0,35 (-84,8%) | 0,60 (-73,9%) |
| Gabungan (47 foto) | 6,94 | 4,32 (-37,7%) | 1,32 (-81,0%) | 1,36 (-80,4%) |

Untuk penjelasan lengkap mengenai metode, pengujian noise, dan pembahasan hasil, bisa langsung melihat file `laporan.pdf`.
