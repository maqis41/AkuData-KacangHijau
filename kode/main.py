"""Entry point 1-perintah untuk Proyek Workshop Akuisisi Data — Topik 3 Studi Kasus B.

Penggunaan (dari root folder proyek_kel1-17_15_06/):
    python main.py
    python kode/main.py
    python kode/main.py --config config.json
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

KODE_DIR = Path(__file__).resolve().parent
if str(KODE_DIR) not in sys.path:
    sys.path.insert(0, str(KODE_DIR))

from src.analysis import run_experiments  # noqa: E402
from src.config import ProjectConfig  # noqa: E402
from src.io_validation import load_and_validate_dataset  # noqa: E402
from src.visualization import (  # noqa: E402
    plot_area_distribution_and_method_comparison,
    plot_batch_and_flatfield_evaluation,
    plot_error_heatmap,
    plot_erosion_tradeoff_curves,
    plot_four_method_comparison,
    plot_image_pipeline_stages,
    plot_mae_filter_per_noise,
    plot_noise_filter_mask_matrix,
    plot_otsu_histograms,
    plot_pipeline_diagram,
    render_annotated_image,
)


def setup_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        ],
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pipeline Penghitungan Biji Kacang Hijau Saling Bersentuhan (Topik 3 - Studi Kasus B)"
    )
    parser.add_argument("--config", type=Path, default=None, help="File konfigurasi JSON (default: config.json)")
    parser.add_argument("--images", type=Path, default=None, help="Folder foto uji (default: data_mentah/images)")
    parser.add_argument("--csv", type=Path, default=None, help="CSV acuan manual (default: data_mentah/jumlah_manual.csv)")
    parser.add_argument("--data-olahan", type=Path, default=None, help="Folder CSV olahan (default: data_olahan)")
    parser.add_argument("--hasil", type=Path, default=None, help="Folder grafik & gambar hasil (default: hasil)")
    args = parser.parse_args()

    cfg = ProjectConfig.from_json(args.config)
    images_dir = args.images if args.images is not None else cfg.images_dir
    manual_csv = args.csv if args.csv is not None else cfg.manual_csv
    csv_dir = args.data_olahan if args.data_olahan is not None else cfg.csv_dir
    results_dir = args.hasil if args.hasil is not None else cfg.results_dir

    grafik_dir = results_dir / "grafik"
    anotasi_dir = results_dir / "anotasi"
    tahapan_dir = results_dir / "tahapan"
    for d in (csv_dir, grafik_dir, anotasi_dir, tahapan_dir):
        d.mkdir(parents=True, exist_ok=True)

    setup_logging(results_dir / "pipeline.log")
    logger = logging.getLogger("main")
    t0 = time.perf_counter()

    logger.info("=== PROYEK WORKSHOP AKUISISI DATA: TOPIK 3 STUDI KASUS B (KACANG HIJAU) ===")
    logger.info("Tahap 1 & 2: Akuisisi dan validasi dataset mentah...")

    try:
        records, val_report = load_and_validate_dataset(
            images_dir=images_dir,
            manual_csv=manual_csv,
            max_dataset_mb=cfg.max_dataset_mb,
            use_flatfield=cfg.use_flatfield,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("Validasi dataset gagal: %s", exc)
        return 1

    logger.info(
        "Dataset valid: %d/%d foto dimuat (%d dilewati), total ukuran = %.2f MB (batas <= %.1f MB).",
        val_report.valid_count,
        val_report.total_rows_csv,
        val_report.skipped_count,
        val_report.total_size_mb,
        cfg.max_dataset_mb,
    )

    logger.info("Tahap 3 & 4: Menjalankan pemrosesan citra, grid filter x noise x erosi, dan analisis MAE...")
    bundle = run_experiments(records, cfg)

    logger.info("Tahap 5: Menyimpan seluruh tabel CSV hasil eksperimen ke %s...", csv_dir)
    bundle.results_df.to_csv(csv_dir / "hasil_pengujian_lengkap.csv", index=False)
    bundle.sweep_df.to_csv(csv_dir / "sweep_kernel_iterasi_erosi.csv", index=False)
    bundle.mae_summary_df.to_csv(csv_dir / "ringkasan_mae_per_kondisi.csv", index=False)
    bundle.filter_vs_noise_df.to_csv(csv_dir / "perbandingan_filter_per_noise.csv", index=False)
    bundle.method_comparison_df.to_csv(csv_dir / "perbandingan_erosi_vs_luas.csv", index=False)
    bundle.per_photo_table_df.to_csv(csv_dir / "tabel_error_per_foto.csv", index=False)
    bundle.area_distribution_df.to_csv(csv_dir / "distribusi_luas_objek.csv", index=False)
    bundle.batch_summary_df.to_csv(csv_dir / "ringkasan_per_batch.csv", index=False)
    bundle.kernel_comparison_df.to_csv(csv_dir / "perbandingan_kernel_5x5_vs_7x7.csv", index=False)

    logger.info("Membuat diagram pipeline 5 tahap + 10 grafik analisis di %s...", grafik_dir)
    plot_pipeline_diagram(grafik_dir / "00_diagram_pipeline_5_tahap.png")
    plot_otsu_histograms(records, grafik_dir / "01_histogram_threshold_otsu.png")
    best_erosion_by_noise = {
        n: (bundle.best_by_noise[n]["kernel"], bundle.best_by_noise[n]["iterasi"]) for n in cfg.noises
    }
    plot_mae_filter_per_noise(
        bundle.results_df,
        best_erosion_by_noise=best_erosion_by_noise,
        best_hybrid=bundle.best_hybrid_clean,
        filters_order=list(cfg.filters),
        noises_order=list(cfg.noises),
        out_path=grafik_dir / "02_mae_filter_per_noise.png",
    )
    heatmap_erosions = [(0, 0), (3, 8), (5, 1), (5, 4), (5, 7), (5, 10), (7, 5), (7, 8)]
    plot_error_heatmap(
        bundle.results_df,
        filters_order=list(cfg.filters),
        noises_order=list(cfg.noises),
        erosion_subset=heatmap_erosions,
        out_path=grafik_dir / "03_heatmap_error_filter_noise_erosi.png",
    )
    plot_erosion_tradeoff_curves(
        bundle.sweep_df,
        out_path=grafik_dir / "04_kurva_kernel_iterasi_erosi.png",
    )
    plot_area_distribution_and_method_comparison(
        bundle.area_distribution_df,
        bundle.method_comparison_df,
        out_path=grafik_dir / "05_histogram_luas_dan_perbandingan_metode.png",
    )
    k_opt, i_opt = bundle.best_erosion_clean
    kh_opt, ih_opt = bundle.best_hybrid_clean
    plot_image_pipeline_stages(
        records=records,
        erosion_kernel=k_opt,
        erosion_iterations=i_opt,
        kernel_shape=cfg.kernel_shape,
        min_area=cfg.min_area,
        out_grafik_path=grafik_dir / "06_tahapan_grayscale_threshold_erosi.png",
        tahapan_dir=tahapan_dir,
    )
    plot_noise_filter_mask_matrix(
        records=records,
        gaussian_sigma=cfg.gaussian_noise_sigma,
        sp_density=cfg.salt_pepper_density,
        mean_ksize=cfg.mean_ksize,
        gaussian_ksize=cfg.gaussian_ksize,
        gaussian_filter_sigma=cfg.gaussian_filter_sigma,
        median_ksize=cfg.median_ksize,
        min_area=cfg.min_area,
        out_path=grafik_dir / "07_matriks_visual_noise_dan_filter.png",
        seed=cfg.noise_seed,
    )
    if "foto_18.jpg" in bundle.annotated_artifacts:
        plot_four_method_comparison(
            art=bundle.annotated_artifacts["foto_18.jpg"],
            erosion_kernel=k_opt,
            erosion_iterations=i_opt,
            hybrid_kernel=kh_opt,
            hybrid_iterations=ih_opt,
            out_path=grafik_dir / "08_perbandingan_4_metode_foto18.png",
        )
    if "foto_01.jpg" in bundle.annotated_artifacts:
        plot_four_method_comparison(
            art=bundle.annotated_artifacts["foto_01.jpg"],
            erosion_kernel=k_opt,
            erosion_iterations=i_opt,
            hybrid_kernel=kh_opt,
            hybrid_iterations=ih_opt,
            out_path=grafik_dir / "09_perbandingan_4_metode_foto01.png",
        )
    plot_batch_and_flatfield_evaluation(
        records=records,
        batch_summary_df=bundle.batch_summary_df,
        out_path=grafik_dir / "10_evaluasi_per_batch_dan_flatfield.png",
    )

    logger.info("Merender %d gambar hasil beranotasi Hybrid...", len(bundle.annotated_artifacts))
    for filename, art in bundle.annotated_artifacts.items():
        rec = art["record"]
        stem = Path(filename).stem
        header = (
            f"{filename} | Manual={rec.jumlah_manual} | K0={art['c_base']} "
            f"| Erosi(K{k_opt}I{i_opt})={art['c_ero']} | Luas={art['est_base']} | Hybrid(K{kh_opt}I{ih_opt})={art['est_hyb']}"
        )
        render_annotated_image(
            bgr=rec.bgr,
            labels=art["labels_hyb"],
            header_text=header,
            out_path=anotasi_dir / f"anotasi_{stem}.png",
            comp_counts=art["counts_hyb_est"],
        )

    elapsed = time.perf_counter() - t0
    logger.info("=== RINGKASAN HASIL UTAMA (N=%d foto, waktu=%.1f detik) ===", len(records), elapsed)
    logger.info("\n%s", bundle.method_comparison_df.to_string(index=False))
    logger.info("\nEvaluasi Terpisah per Batch:\n%s", bundle.batch_summary_df.to_string(index=False))
    logger.info("\nPerbandingan Konsistensi Kernel (3x3 vs 5x5 vs 7x7):\n%s", bundle.kernel_comparison_df.to_string(index=False))
    logger.info("\nPerbandingan Filter per Jenis Noise:\n%s", bundle.filter_vs_noise_df.to_string(index=False))
    logger.info("CSV olahan tersimpan di: %s | Grafik & gambar di: %s", csv_dir, results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
