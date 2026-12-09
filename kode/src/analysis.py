"""Tahap 4: Eksekusi grid eksperimen, ringkasan MAE per kondisi noise, dan perbandingan metode."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import ProjectConfig
from .io_validation import PhotoRecord
from .processing import (
    add_noise,
    apply_filter,
    erode_and_label,
    estimate_count_by_area,
    estimate_count_by_area_detailed,
    segment_binary,
)

logger = logging.getLogger(__name__)


@dataclass
class ExperimentBundle:
    """Kumpulan seluruh DataFrame hasil eksperimen dan metadata konfigurasi terbaik."""

    results_df: pd.DataFrame
    sweep_df: pd.DataFrame
    mae_summary_df: pd.DataFrame
    filter_vs_noise_df: pd.DataFrame
    method_comparison_df: pd.DataFrame
    per_photo_table_df: pd.DataFrame
    area_distribution_df: pd.DataFrame
    batch_summary_df: pd.DataFrame
    kernel_comparison_df: pd.DataFrame
    best_by_noise: dict[str, dict[str, Any]]
    best_erosion_clean: tuple[int, int]
    best_hybrid_clean: tuple[int, int]
    annotated_artifacts: dict[str, dict[str, Any]]


def run_experiments(records: list[PhotoRecord], cfg: ProjectConfig) -> ExperimentBundle:
    """Menjalankan seluruh eksperimen filter x noise x erosi dan menghitung metrik evaluasi."""
    grid_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []

    # Cache binary masks per (filename, noise, filter) agar tidak menghitung Otsu & filter berulang
    for idx_rec, rec in enumerate(records, start=1):
        logger.info("[%02d/%02d] Memproses %s (manual=%d)...", idx_rec, len(records), rec.filename, rec.jumlah_manual)
        truth = rec.jumlah_manual

        for noise_name in cfg.noises:
            noisy = add_noise(
                rec.gray,
                noise_type=noise_name,
                gaussian_sigma=cfg.gaussian_noise_sigma,
                sp_density=cfg.salt_pepper_density,
                seed=cfg.noise_seed + idx_rec,
            )

            for filter_name in cfg.filters:
                filtered = apply_filter(
                    noisy,
                    filter_name=filter_name,
                    mean_ksize=cfg.mean_ksize,
                    gaussian_ksize=cfg.gaussian_ksize,
                    gaussian_sigma=cfg.gaussian_filter_sigma,
                    median_ksize=cfg.median_ksize,
                )
                binary_u8, t_otsu = segment_binary(
                    filtered, fill_holes=cfg.fill_holes, exclude_border=cfg.exclude_border
                )

                # Hitung jumlah komponen mentah tanpa filter min_area (khusus K=0) untuk transparansi noise
                _, raw_count_k0, _ = erode_and_label(
                    binary_u8, kernel_size=0, iterations=0, min_area=1, kernel_shape=cfg.kernel_shape
                )

                # 1) Grid penuh (noise x filter x erosions_grid)
                for kernel, iterations in cfg.erosions_grid:
                    _, det_cc, areas = erode_and_label(
                        binary_u8,
                        kernel_size=kernel,
                        iterations=iterations,
                        min_area=cfg.min_area,
                        kernel_shape=cfg.kernel_shape,
                        return_labels=False,
                    )
                    est_area, med_area, n_merged = estimate_count_by_area(
                        areas, ratio_threshold=cfg.area_merge_ratio
                    )

                    grid_rows.append(
                        {
                            "filename": rec.filename,
                            "batch": rec.batch,
                            "jumlah_manual": truth,
                            "noise": noise_name,
                            "filter": filter_name,
                            "kernel": kernel,
                            "iterasi": iterations,
                            "threshold_otsu": t_otsu,
                            "deteksi_raw_k0": raw_count_k0 if kernel == 0 else np.nan,
                            "deteksi_cc": det_cc,
                            "error_cc": abs(det_cc - truth),
                            "selisih_cc": det_cc - truth,
                            "deteksi_estimasi_luas": est_area,
                            "error_estimasi_luas": abs(est_area - truth),
                            "median_luas_px": round(med_area, 1),
                            "klaster_terdeteksi": n_merged,
                        }
                    )

                # 2) Sweep halus kernel x iterasi khusus pada citra bersih (menjawab Pertanyaan #2)
                if noise_name == "tanpa_noise" and filter_name == "tanpa_filter":
                    for kernel, iterations in cfg.erosions_sweep:
                        _, det_cc, areas = erode_and_label(
                            binary_u8,
                            kernel_size=kernel,
                            iterations=iterations,
                            min_area=cfg.min_area,
                            kernel_shape=cfg.kernel_shape,
                            return_labels=False,
                        )
                        est_area, med_area, n_merged = estimate_count_by_area(
                            areas, ratio_threshold=cfg.area_merge_ratio
                        )
                        sweep_rows.append(
                            {
                                "filename": rec.filename,
                                "batch": rec.batch,
                                "jumlah_manual": truth,
                                "noise": noise_name,
                                "filter": filter_name,
                                "kernel": kernel,
                                "iterasi": iterations,
                                "deteksi_cc": det_cc,
                                "error_cc": abs(det_cc - truth),
                                "deteksi_estimasi_luas": est_area,
                                "error_estimasi_luas": abs(est_area - truth),
                                "median_luas_px": round(med_area, 1),
                                "klaster_terdeteksi": n_merged,
                            }
                        )

    results_df = pd.DataFrame(grid_rows)
    sweep_df = pd.DataFrame(sweep_rows)

    # Ringkasan MAE per kondisi (DIPISAH per noise — memperbaiki bug Colab sebelumnya!)
    mae_summary_df = (
        results_df.groupby(["noise", "filter", "kernel", "iterasi"], as_index=False)
        .agg(
            MAE_cc=("error_cc", "mean"),
            MAE_estimasi_luas=("error_estimasi_luas", "mean"),
            rata2_deteksi_cc=("deteksi_cc", "mean"),
            rata2_deteksi_luas=("deteksi_estimasi_luas", "mean"),
            rata2_manual=("jumlah_manual", "mean"),
            std_error_cc=("error_cc", "std"),
        )
        .sort_values(["noise", "MAE_cc", "kernel", "iterasi"])
        .reset_index(drop=True)
    )

    # Konfigurasi terbaik untuk masing-masing kondisi noise memakai kernel seragam (preferred_kernel=5)
    best_by_noise: dict[str, dict[str, Any]] = {}
    for noise_name in cfg.noises:
        sub_m = mae_summary_df[
            (mae_summary_df["noise"] == noise_name) & (mae_summary_df["kernel"] == cfg.preferred_kernel)
        ].sort_values(["MAE_cc", "kernel", "iterasi"])
        if sub_m.empty:
            sub_m = mae_summary_df[mae_summary_df["noise"] == noise_name].sort_values(
                ["MAE_cc", "kernel", "iterasi"]
            )
        top = sub_m.iloc[0]
        best_by_noise[noise_name] = {
            "filter": str(top["filter"]),
            "kernel": int(top["kernel"]),
            "iterasi": int(top["iterasi"]),
            "MAE_cc": float(top["MAE_cc"]),
            "MAE_estimasi_luas": float(top["MAE_estimasi_luas"]),
        }

    # Erosi optimal & Hybrid optimal pada citra bersih dengan ukuran kernel seragam (preferred_kernel=5)
    clean_sweep_mae = (
        sweep_df.groupby(["kernel", "iterasi"], as_index=False)
        .agg(MAE_cc=("error_cc", "mean"), MAE_luas=("error_estimasi_luas", "mean"))
    )
    pref_sweep = clean_sweep_mae[clean_sweep_mae["kernel"] == cfg.preferred_kernel]
    if pref_sweep.empty:
        pref_sweep = clean_sweep_mae[clean_sweep_mae["kernel"] > 0]

    ero_only = pref_sweep.sort_values(["MAE_cc", "iterasi"]).iloc[0]
    best_erosion_clean = (int(ero_only["kernel"]), int(ero_only["iterasi"]))

    hybrid_opt = pref_sweep.sort_values(["MAE_luas", "iterasi"]).iloc[0]
    best_hybrid_clean = (int(hybrid_opt["kernel"]), int(hybrid_opt["iterasi"]))

    # Tabel perbandingan eksplisit konsistensi kernel (3x3 vs 5x5 vs 7x7) — menjawab Revisi Dosen #1
    kcomp_rows = []
    for k_val in sorted(k for k in clean_sweep_mae["kernel"].unique() if k > 0):
        sub_k = clean_sweep_mae[clean_sweep_mae["kernel"] == k_val]
        best_k_ero = sub_k.sort_values(["MAE_cc", "iterasi"]).iloc[0]
        best_k_hyb = sub_k.sort_values(["MAE_luas", "iterasi"]).iloc[0]
        it_e = int(best_k_ero["iterasi"])
        it_h = int(best_k_hyb["iterasi"])
        s_ke = sweep_df[(sweep_df["kernel"] == k_val) & (sweep_df["iterasi"] == it_e)]
        s_kh = sweep_df[(sweep_df["kernel"] == k_val) & (sweep_df["iterasi"] == it_h)]
        kcomp_rows.append(
            {
                "kernel": f"{k_val}x{k_val}",
                "erosi_terbaik_iterasi": it_e,
                "MAE_erosi_gabungan": round(float(s_ke["error_cc"].mean()), 3),
                "MAE_erosi_batch_01": round(float(s_ke[s_ke["batch"] == "batch_01"]["error_cc"].mean()), 3),
                "MAE_erosi_batch_02": round(float(s_ke[s_ke["batch"] == "batch_02"]["error_cc"].mean()), 3)
                if (s_ke["batch"] == "batch_02").any()
                else np.nan,
                "hybrid_terbaik_iterasi": it_h,
                "MAE_hybrid_gabungan": round(float(s_kh["error_estimasi_luas"].mean()), 3),
                "MAE_hybrid_batch_01": round(float(s_kh[s_kh["batch"] == "batch_01"]["error_estimasi_luas"].mean()), 3),
                "MAE_hybrid_batch_02": round(float(s_kh[s_kh["batch"] == "batch_02"]["error_estimasi_luas"].mean()), 3)
                if (s_kh["batch"] == "batch_02").any()
                else np.nan,
                "dipilih_seragam": "YA" if k_val == cfg.preferred_kernel else "PEMBANDING",
            }
        )
    kernel_comparison_df = pd.DataFrame(kcomp_rows)

    # Tabel perbandingan tanpa filter vs dengan filter untuk tiap jenis noise (termasuk Hybrid — Revisi Dosen #4)
    fvn_rows = []
    kh, ih = best_hybrid_clean
    for noise_name in cfg.noises:
        k_opt = best_by_noise[noise_name]["kernel"]
        i_opt = best_by_noise[noise_name]["iterasi"]
        for filter_name in cfg.filters:
            s0 = results_df[
                (results_df["noise"] == noise_name)
                & (results_df["filter"] == filter_name)
                & (results_df["kernel"] == 0)
                & (results_df["iterasi"] == 0)
            ]
            so = results_df[
                (results_df["noise"] == noise_name)
                & (results_df["filter"] == filter_name)
                & (results_df["kernel"] == k_opt)
                & (results_df["iterasi"] == i_opt)
            ]
            sh = results_df[
                (results_df["noise"] == noise_name)
                & (results_df["filter"] == filter_name)
                & (results_df["kernel"] == kh)
                & (results_df["iterasi"] == ih)
            ]
            fvn_rows.append(
                {
                    "noise": noise_name,
                    "filter": filter_name,
                    "MAE_tanpa_erosi": round(float(s0["error_cc"].mean()), 3),
                    "rata2_deteksi_raw_k0": round(float(s0["deteksi_raw_k0"].mean()), 1),
                    "erosi_optimal_label": f"K{k_opt}_I{i_opt}",
                    "MAE_erosi_optimal": round(float(so["error_cc"].mean()), 3),
                    "MAE_estimasi_luas_k0": round(float(s0["error_estimasi_luas"].mean()), 3),
                    "hybrid_label": f"K{kh}_I{ih}",
                    "MAE_hybrid": round(float(sh["error_estimasi_luas"].mean()), 3),
                }
            )
    filter_vs_noise_df = pd.DataFrame(fvn_rows)

    # Tabel perbandingan 4 metode utama pada citra bersih (menjawab Pertanyaan #1 & Kreasi #3)
    s_base = sweep_df[(sweep_df["kernel"] == 0) & (sweep_df["iterasi"] == 0)]
    s_ero = sweep_df[
        (sweep_df["kernel"] == best_erosion_clean[0]) & (sweep_df["iterasi"] == best_erosion_clean[1])
    ]
    s_hyb = sweep_df[
        (sweep_df["kernel"] == best_hybrid_clean[0]) & (sweep_df["iterasi"] == best_hybrid_clean[1])
    ]

    mae_base = float(s_base["error_cc"].mean())
    mae_ero = float(s_ero["error_cc"].mean())
    mae_area = float(s_base["error_estimasi_luas"].mean())
    mae_hyb = float(s_hyb["error_estimasi_luas"].mean())

    method_comparison_df = pd.DataFrame(
        [
            {
                "metode": "1. Tanpa Erosi (ndimage.label)",
                "konfigurasi": "K=0, It=0",
                "MAE": round(mae_base, 3),
                "penurunan_vs_baseline_objek": 0.0,
                "penurunan_vs_baseline_persen": 0.0,
                "rata2_terdeteksi": round(float(s_base["deteksi_cc"].mean()), 2),
                "rata2_manual": round(float(s_base["jumlah_manual"].mean()), 2),
            },
            {
                "metode": f"2. Erosi Optimal (K{best_erosion_clean[0]}_I{best_erosion_clean[1]})",
                "konfigurasi": f"Elips {best_erosion_clean[0]}x{best_erosion_clean[0]}, It={best_erosion_clean[1]}",
                "MAE": round(mae_ero, 3),
                "penurunan_vs_baseline_objek": round(mae_base - mae_ero, 3),
                "penurunan_vs_baseline_persen": round((mae_base - mae_ero) / mae_base * 100.0, 2) if mae_base > 0 else 0.0,
                "rata2_terdeteksi": round(float(s_ero["deteksi_cc"].mean()), 2),
                "rata2_manual": round(float(s_ero["jumlah_manual"].mean()), 2),
            },
            {
                "metode": "3. Estimasi Luas (>1.5x Median)",
                "konfigurasi": "Tanpa erosi + aturan luas",
                "MAE": round(mae_area, 3),
                "penurunan_vs_baseline_objek": round(mae_base - mae_area, 3),
                "penurunan_vs_baseline_persen": round((mae_base - mae_area) / mae_base * 100.0, 2) if mae_base > 0 else 0.0,
                "rata2_terdeteksi": round(float(s_base["deteksi_estimasi_luas"].mean()), 2),
                "rata2_manual": round(float(s_base["jumlah_manual"].mean()), 2),
            },
            {
                "metode": f"4. Erosi Ringan + Estimasi Luas",
                "konfigurasi": f"Elips {best_hybrid_clean[0]}x{best_hybrid_clean[0]}, It={best_hybrid_clean[1]} + luas",
                "MAE": round(mae_hyb, 3),
                "penurunan_vs_baseline_objek": round(mae_base - mae_hyb, 3),
                "penurunan_vs_baseline_persen": round((mae_base - mae_hyb) / mae_base * 100.0, 2) if mae_base > 0 else 0.0,
                "rata2_terdeteksi": round(float(s_hyb["deteksi_estimasi_luas"].mean()), 2),
                "rata2_manual": round(float(s_hyb["jumlah_manual"].mean()), 2),
            },
        ]
    )

    # Evaluasi terpisah per batch (Opsi A: Batch 1, Batch 2, Gabungan)
    batch_rows = []
    batch_groups: list[tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = []
    for b_name in sorted(sweep_df["batch"].unique()):
        batch_groups.append(
            (
                b_name,
                s_base[s_base["batch"] == b_name],
                s_ero[s_ero["batch"] == b_name],
                s_hyb[s_hyb["batch"] == b_name],
            )
        )
    batch_groups.append(("gabungan", s_base, s_ero, s_hyb))

    for b_lbl, sb, se, sh in batch_groups:
        n_b = len(sb)
        m_base = float(sb["error_cc"].mean())
        m_ero = float(se["error_cc"].mean())
        m_area = float(sb["error_estimasi_luas"].mean())
        m_hyb = float(sh["error_estimasi_luas"].mean())
        batch_rows.append(
            {
                "batch": b_lbl,
                "jumlah_foto": n_b,
                "rentang_manual": f"{int(sb['jumlah_manual'].min())}-{int(sb['jumlah_manual'].max())}",
                "rata2_manual": round(float(sb["jumlah_manual"].mean()), 2),
                "MAE_tanpa_erosi": round(m_base, 3),
                "MAE_erosi_optimal": round(m_ero, 3),
                "MAE_estimasi_luas": round(m_area, 3),
                "MAE_hybrid": round(m_hyb, 3),
                "penurunan_erosi_persen": round((m_base - m_ero) / m_base * 100.0, 2) if m_base > 0 else 0.0,
                "penurunan_hybrid_persen": round((m_base - m_hyb) / m_base * 100.0, 2) if m_base > 0 else 0.0,
            }
        )
    batch_summary_df = pd.DataFrame(batch_rows)

    # Hasilkan label anotasi lengkap (4 metode) & distribusi luas per foto pada citra bersih
    per_photo_rows = []
    area_rows = []
    annotated_artifacts: dict[str, dict[str, Any]] = {}

    for rec in records:
        binary_u8, t_otsu = segment_binary(
            rec.gray, fill_holes=cfg.fill_holes, exclude_border=cfg.exclude_border
        )

        lbl_base, c_base, areas_base = erode_and_label(
            binary_u8, kernel_size=0, iterations=0, min_area=cfg.min_area,
            kernel_shape=cfg.kernel_shape, return_labels=True,
        )
        est_base, med_base, merged_base, counts_base_est = estimate_count_by_area_detailed(
            areas_base, cfg.area_merge_ratio
        )

        lbl_ero, c_ero, areas_ero = erode_and_label(
            binary_u8,
            kernel_size=best_erosion_clean[0],
            iterations=best_erosion_clean[1],
            min_area=cfg.min_area,
            kernel_shape=cfg.kernel_shape,
            return_labels=True,
        )

        lbl_hyb, c_hyb_cc, areas_hyb = erode_and_label(
            binary_u8,
            kernel_size=best_hybrid_clean[0],
            iterations=best_hybrid_clean[1],
            min_area=cfg.min_area,
            kernel_shape=cfg.kernel_shape,
            return_labels=True,
        )
        est_hyb, med_hyb, merged_hyb, counts_hyb_est = estimate_count_by_area_detailed(
            areas_hyb, cfg.area_merge_ratio
        )

        # Ambil juga error pada kondisi noise gaussian (median) & salt_pepper (median) pada erosi optimal
        g_row = results_df[
            (results_df["filename"] == rec.filename)
            & (results_df["noise"] == "gaussian")
            & (results_df["filter"] == best_by_noise["gaussian"]["filter"])
            & (results_df["kernel"] == best_by_noise["gaussian"]["kernel"])
            & (results_df["iterasi"] == best_by_noise["gaussian"]["iterasi"])
        ].iloc[0]
        sp_row = results_df[
            (results_df["filename"] == rec.filename)
            & (results_df["noise"] == "salt_pepper")
            & (results_df["filter"] == best_by_noise["salt_pepper"]["filter"])
            & (results_df["kernel"] == best_by_noise["salt_pepper"]["kernel"])
            & (results_df["iterasi"] == best_by_noise["salt_pepper"]["iterasi"])
        ].iloc[0]

        per_photo_rows.append(
            {
                "filename": rec.filename,
                "id_asli": rec.id_asli,
                "batch": rec.batch,
                "jumlah_manual": rec.jumlah_manual,
                "threshold_otsu": t_otsu,
                "deteksi_tanpa_erosi": c_base,
                "error_tanpa_erosi": abs(c_base - rec.jumlah_manual),
                "deteksi_erosi_optimal": c_ero,
                "error_erosi_optimal": abs(c_ero - rec.jumlah_manual),
                "deteksi_estimasi_luas": est_base,
                "error_estimasi_luas": abs(est_base - rec.jumlah_manual),
                "deteksi_hybrid_erosi_luas": est_hyb,
                "error_hybrid_erosi_luas": abs(est_hyb - rec.jumlah_manual),
                "error_gaussian_terbaik": int(g_row["error_cc"]),
                "error_salt_pepper_terbaik": int(sp_row["error_cc"]),
                "klaster_gt_1_5x_median": merged_base,
                "median_luas_px": round(med_base, 1),
            }
        )

        for oid, a in enumerate(areas_base, start=1):
            area_rows.append(
                {
                    "filename": rec.filename,
                    "kondisi": "tanpa_erosi",
                    "id_objek": oid,
                    "luas_piksel": int(a),
                    "lebih_dari_1_5x_median": bool(med_base > 0 and float(a) > cfg.area_merge_ratio * med_base),
                }
            )
        for oid, a in enumerate(areas_ero, start=1):
            area_rows.append(
                {
                    "filename": rec.filename,
                    "kondisi": f"erosi_K{best_erosion_clean[0]}_I{best_erosion_clean[1]}",
                    "id_objek": oid,
                    "luas_piksel": int(a),
                    "lebih_dari_1_5x_median": False,
                }
            )

        annotated_artifacts[rec.filename] = {
            "record": rec,
            "labels": lbl_ero,
            "labels_base": lbl_base,
            "labels_ero": lbl_ero,
            "labels_hyb": lbl_hyb,
            "counts_base_est": counts_base_est,
            "counts_hyb_est": counts_hyb_est,
            "c_base": c_base,
            "c_ero": c_ero,
            "c_hyb_cc": c_hyb_cc,
            "est_base": est_base,
            "est_hyb": est_hyb,
            "merged_base": merged_base,
            "merged_hyb": merged_hyb,
        }

    return ExperimentBundle(
        results_df=results_df,
        sweep_df=sweep_df,
        mae_summary_df=mae_summary_df,
        filter_vs_noise_df=filter_vs_noise_df,
        method_comparison_df=method_comparison_df,
        per_photo_table_df=pd.DataFrame(per_photo_rows),
        area_distribution_df=pd.DataFrame(area_rows),
        batch_summary_df=batch_summary_df,
        kernel_comparison_df=kernel_comparison_df,
        best_by_noise=best_by_noise,
        best_erosion_clean=best_erosion_clean,
        best_hybrid_clean=best_hybrid_clean,
        annotated_artifacts=annotated_artifacts,
    )
