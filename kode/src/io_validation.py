"""Tahap 1 & 2: Akuisisi, validasi dataset, dan penanganan error berkas."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .processing import normalize_illumination_flatfield

logger = logging.getLogger(__name__)


@dataclass
class PhotoRecord:
    """Representasi satu foto uji yang sudah lolos validasi."""

    filename: str
    path: Path
    jumlah_manual: int
    batch: str
    id_asli: str
    catatan_verifikasi: str
    bgr: np.ndarray
    gray: np.ndarray
    gray_raw: np.ndarray


@dataclass
class ValidationReport:
    """Ringkasan hasil validasi dataset sebelum pemrosesan."""

    total_rows_csv: int
    valid_count: int
    skipped_count: int
    total_size_mb: float
    warnings: list[str]


def load_and_validate_dataset(
    images_dir: Path,
    manual_csv: Path,
    max_dataset_mb: float = 20.0,
    use_flatfield: bool = True,
) -> tuple[list[PhotoRecord], ValidationReport]:
    """Membaca CSV ground truth dan memvalidasi setiap foto uji dengan aman.

    Jika ada file hilang, rusak, atau bernilai manual tidak valid, fungsi mencatat
    peringatan yang jelas dan melanjutkan ke foto berikutnya tanpa menghentikan program.
    """
    if not images_dir.exists() or not images_dir.is_dir():
        raise FileNotFoundError(f"Folder gambar tidak ditemukan: {images_dir}")
    if not manual_csv.exists() or not manual_csv.is_file():
        raise FileNotFoundError(f"Berkas CSV ground truth tidak ditemukan: {manual_csv}")

    try:
        df = pd.read_csv(manual_csv)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Berkas CSV kosong: {manual_csv}") from exc
    except Exception as exc:
        raise ValueError(f"Gagal membaca CSV {manual_csv}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Berkas CSV tidak memiliki baris data: {manual_csv}")

    required_cols = {"filename", "jumlah_manual"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Kolom wajib hilang di CSV ({manual_csv.name}): {sorted(missing_cols)}")

    records: list[PhotoRecord] = []
    warnings: list[str] = []
    total_bytes = 0

    for idx, row in df.iterrows():
        filename = str(row["filename"]).strip()
        if not filename or filename.lower() == "nan":
            msg = f"Baris {idx + 2}: nama file kosong, dilewati."
            logger.warning(msg)
            warnings.append(msg)
            continue

        try:
            manual_count = int(row["jumlah_manual"])
            if manual_count <= 0:
                raise ValueError("jumlah_manual harus > 0")
        except (ValueError, TypeError):
            msg = f"Baris {idx + 2} ({filename}): nilai jumlah_manual tidak valid ({row['jumlah_manual']}), dilewati."
            logger.warning(msg)
            warnings.append(msg)
            continue

        img_path = images_dir / filename
        if not img_path.exists():
            msg = f"Foto tidak ditemukan (dilewati): {img_path}"
            logger.warning(msg)
            warnings.append(msg)
            continue

        bgr = cv2.imread(str(img_path))
        if bgr is None or bgr.size == 0:
            msg = f"Foto rusak atau tidak dapat dibaca OpenCV (dilewati): {img_path}"
            logger.warning(msg)
            warnings.append(msg)
            continue

        gray_raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = normalize_illumination_flatfield(gray_raw) if use_flatfield else gray_raw.copy()
        total_bytes += img_path.stat().st_size

        records.append(
            PhotoRecord(
                filename=filename,
                path=img_path,
                jumlah_manual=manual_count,
                batch=str(row["batch"]) if "batch" in df.columns and pd.notna(row["batch"]) else "batch_01",
                id_asli=str(row["id_asli"]) if "id_asli" in df.columns and pd.notna(row["id_asli"]) else "-",
                catatan_verifikasi=(
                    str(row["catatan_verifikasi"])
                    if "catatan_verifikasi" in df.columns and pd.notna(row["catatan_verifikasi"])
                    else ""
                ),
                bgr=bgr,
                gray=gray,
                gray_raw=gray_raw,
            )
        )

    total_size_mb = total_bytes / (1024 * 1024)
    if total_size_mb > max_dataset_mb:
        msg = f"Total ukuran dataset ({total_size_mb:.2f} MB) melebihi batas {max_dataset_mb:.1f} MB."
        logger.warning(msg)
        warnings.append(msg)

    if not records:
        raise RuntimeError(
            "Tidak ada satu pun foto valid yang berhasil dimuat. "
            "Periksa isi data/jumlah_manual.csv dan folder data/images/."
        )

    report = ValidationReport(
        total_rows_csv=len(df),
        valid_count=len(records),
        skipped_count=len(df) - len(records),
        total_size_mb=total_size_mb,
        warnings=warnings,
    )
    return records, report
