"""Konfigurasi terpusat eksperimen penghitungan objek biji kacang hijau.

Seluruh parameter dapat dibaca dari file ``config.json`` di root folder proyek
agar parameter tidak tertanam mati di dalam kode.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


def _default_project_root() -> Path:
    """Mengembalikan folder root proyek (proyek_kel1-17_15_06/)."""
    return Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class ProjectConfig:
    """Parameter pipeline untuk citra kamera HP (Batch 1 & Batch 2, N=47)."""

    project_root: Path = field(default_factory=_default_project_root)
    max_dataset_mb: float = 20.0

    # Perataan cahaya klasik (mengatasi sudut gelap flash pada Batch 2 tanpa ML/AI)
    use_flatfield: bool = True
    exclude_border: bool = True

    # Kondisi uji noise buatan (reproducible dengan seed tetap)
    noises: tuple[str, ...] = ("tanpa_noise", "gaussian", "salt_pepper")
    noise_seed: int = 42
    gaussian_noise_sigma: float = 25.0
    salt_pepper_density: float = 0.10  # 5% salt + 5% pepper

    # Kondisi uji filter spasial
    filters: tuple[str, ...] = ("tanpa_filter", "mean", "gaussian", "median")
    mean_ksize: int = 5
    gaussian_ksize: int = 5
    gaussian_filter_sigma: float = 1.5
    median_ksize: int = 5

    # Penyeragaman ukuran kernel erosi (5x5 vs 7x7)
    kernel_shape: str = "ellipse"
    preferred_kernel: int = 5
    erosions_grid: tuple[tuple[int, int], ...] = (
        (0, 0),
        (3, 4), (3, 8),
        (5, 1), (5, 3), (5, 4), (5, 6), (5, 7), (5, 8), (5, 9), (5, 10),
        (7, 4), (7, 5), (7, 6), (7, 8),
    )

    # Sweep halus kernel x iterasi untuk menjawab Pertanyaan Eksplorasi #2
    erosions_sweep: tuple[tuple[int, int], ...] = (
        (0, 0),
        (3, 2), (3, 4), (3, 6), (3, 8), (3, 10), (3, 12),
        (5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (5, 7), (5, 8), (5, 9), (5, 10), (5, 12),
        (7, 1), (7, 2), (7, 3), (7, 4), (7, 5), (7, 6), (7, 7), (7, 8), (7, 10),
    )

    # Filter area minimum (piksel) agar bintik noise kecil tidak dihitung sebagai biji
    min_area: int = 60
    fill_holes: bool = True

    # Kreasi #3: rasio ambang gabungan objek berbasis median luas tiap foto
    area_merge_ratio: float = 1.5

    @classmethod
    def from_json(cls, config_path: Path | None = None) -> "ProjectConfig":
        """Memuat parameter dari config.json; fallback ke nilai default jika belum ada."""
        root = _default_project_root()
        path = config_path if config_path is not None else root / "config.json"
        if not path.exists():
            return cls(project_root=root)

        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            project_root=root,
            max_dataset_mb=float(raw.get("max_dataset_mb", 20.0)),
            use_flatfield=bool(raw.get("use_flatfield", True)),
            exclude_border=bool(raw.get("exclude_border", True)),
            noises=tuple(raw.get("noises", ("tanpa_noise", "gaussian", "salt_pepper"))),
            noise_seed=int(raw.get("noise_seed", 42)),
            gaussian_noise_sigma=float(raw.get("gaussian_noise_sigma", 25.0)),
            salt_pepper_density=float(raw.get("salt_pepper_density", 0.10)),
            filters=tuple(raw.get("filters", ("tanpa_filter", "mean", "gaussian", "median"))),
            mean_ksize=int(raw.get("mean_ksize", 5)),
            gaussian_ksize=int(raw.get("gaussian_ksize", 5)),
            gaussian_filter_sigma=float(raw.get("gaussian_filter_sigma", 1.5)),
            median_ksize=int(raw.get("median_ksize", 5)),
            kernel_shape=str(raw.get("kernel_shape", "ellipse")),
            preferred_kernel=int(raw.get("preferred_kernel", 5)),
            erosions_grid=tuple((int(k), int(it)) for k, it in raw.get("erosions_grid", cls.erosions_grid)),
            erosions_sweep=tuple((int(k), int(it)) for k, it in raw.get("erosions_sweep", cls.erosions_sweep)),
            min_area=int(raw.get("min_area", 60)),
            fill_holes=bool(raw.get("fill_holes", True)),
            area_merge_ratio=float(raw.get("area_merge_ratio", 1.5)),
        )

    @property
    def raw_data_dir(self) -> Path:
        return self.project_root / "data_mentah"

    @property
    def images_dir(self) -> Path:
        return self.raw_data_dir / "images"

    @property
    def manual_csv(self) -> Path:
        return self.raw_data_dir / "jumlah_manual.csv"

    @property
    def processed_dir(self) -> Path:
        return self.project_root / "data_olahan"

    @property
    def results_dir(self) -> Path:
        return self.project_root / "hasil"

    @property
    def csv_dir(self) -> Path:
        return self.processed_dir

    @property
    def grafik_dir(self) -> Path:
        return self.results_dir / "grafik"

    @property
    def tahapan_dir(self) -> Path:
        return self.results_dir / "tahapan"

    @property
    def anotasi_dir(self) -> Path:
        return self.results_dir / "anotasi"
