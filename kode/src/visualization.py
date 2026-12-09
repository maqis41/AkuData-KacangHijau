"""Tahap 5: Visualisasi 10 grafik analisis (dioptimalkan untuk keterbacaan cetak A4) & anotasi bebas-overlap."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from .io_validation import PhotoRecord
from .processing import (
    add_noise,
    apply_filter,
    erode_and_label,
    otsu_numpy,
    segment_binary,
)

plt.rcParams.update(
    {
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 9.5,
    }
)


def plot_otsu_histograms(records: list[PhotoRecord], out_path: Path) -> None:
    """Grafik 1: Histogram intensitas grayscale & posisi threshold Otsu pada 4 foto representatif."""
    sorted_rec = sorted(records, key=lambda r: r.jumlah_manual)
    n = len(sorted_rec)
    pick_idx = [0, n // 3, (2 * n) // 3, n - 1] if n >= 4 else list(range(n))
    picks = [sorted_rec[i] for i in pick_idx]

    cols = min(2, len(picks))
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10.6, 3.9 * rows), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()
    k_fmt = FuncFormatter(lambda y, _: f"{int(y/1000)}k" if y >= 1000 else f"{int(y)}")

    for ax, rec in zip(axes_flat, picks):
        t_otsu = otsu_numpy(rec.gray)
        hist = np.bincount(rec.gray.ravel(), minlength=256)
        ax.bar(np.arange(256), hist, width=1.0, color="#335C67", alpha=0.85, edgecolor="none")
        ax.axvline(t_otsu, color="#D95F02", linestyle="--", linewidth=2.2, label=f"Threshold Otsu = {t_otsu}")
        ax.axvspan(0, t_otsu, color="#D95F02", alpha=0.09, label="Area objek (biji)")
        ax.axvspan(t_otsu, 255, color="#99C1DE", alpha=0.11, label="Area latar (kertas)")
        ax.set_title(f"{rec.filename}  (Manual = {rec.jumlah_manual} biji, T = {t_otsu})", fontweight="bold", fontsize=11)
        ax.set_xlabel("Intensitas Grayscale (0–255)")
        ax.set_ylabel("Jumlah Piksel")
        ax.yaxis.set_major_formatter(k_fmt)
        ax.set_xlim(0, 255)
        ax.legend(loc="upper left", fontsize=9.2, frameon=True, framealpha=0.92)

    for ax in axes_flat[len(picks) :]:
        ax.axis("off")

    fig.suptitle(
        "Pemilihan Threshold Otsu (Manual NumPy) dari Histogram Citra",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_mae_filter_per_noise(
    results_df: pd.DataFrame,
    best_erosion_by_noise: dict[str, tuple[int, int]],
    best_hybrid: tuple[int, int],
    filters_order: list[str],
    noises_order: list[str],
    out_path: Path,
) -> None:
    """Grafik 2: Susunan 3x1 vertikal agar lebar penuh A4 & angka batang mudah dibaca."""
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 10.2), dpi=150)
    noise_labels = {
        "tanpa_noise": "Tanpa Noise",
        "gaussian": "Gaussian Noise (σ=25)",
        "salt_pepper": "Salt & Pepper (10%)",
    }
    filter_labels = {
        "tanpa_filter": "Tanpa Filter",
        "mean": "Mean (5x5)",
        "gaussian": "Gaussian (5x5)",
        "median": "Median (5x5)",
    }
    colors = ["#4A5568", "#2B6CB0", "#DD6B20", "#2F855A"]

    df_no_ero = results_df[(results_df["kernel"] == 0) & (results_df["iterasi"] == 0)]
    piv_no_ero = (
        df_no_ero.pivot_table(index="noise", columns="filter", values="error_cc", aggfunc="mean")
        .reindex(index=noises_order, columns=filters_order)
    )

    opt_rows = []
    for n_name in noises_order:
        k_opt, i_opt = best_erosion_by_noise[n_name]
        opt_rows.append(
            results_df[
                (results_df["noise"] == n_name)
                & (results_df["kernel"] == k_opt)
                & (results_df["iterasi"] == i_opt)
            ]
        )
    piv_opt_ero = (
        pd.concat(opt_rows, ignore_index=True)
        .pivot_table(index="noise", columns="filter", values="error_cc", aggfunc="mean")
        .reindex(index=noises_order, columns=filters_order)
    )

    kh, ih = best_hybrid
    df_hyb = results_df[(results_df["kernel"] == kh) & (results_df["iterasi"] == ih)]
    piv_hyb = (
        df_hyb.pivot_table(index="noise", columns="filter", values="error_estimasi_luas", aggfunc="mean")
        .reindex(index=noises_order, columns=filters_order)
    )

    for idx_p, (ax, piv, title) in enumerate(
        [
            (axes[0], piv_no_ero, "1. Tanpa Erosi (K=0, It=0)"),
            (axes[1], piv_opt_ero, "2. Erosi Optimal (Kernel Seragam 5x5)"),
            (axes[2], piv_hyb, f"3. Hybrid (Erosi Ringan 5x5 It={ih} + Estimasi Luas)"),
        ]
    ):
        x = np.arange(len(noises_order))
        width = 0.19
        vmax = float(np.nanmax(piv.values))
        for fi, f_name in enumerate(filters_order):
            vals = piv[f_name].values
            bars = ax.bar(
                x + (fi - 1.5) * width,
                vals,
                width=width,
                label=filter_labels.get(f_name, f_name),
                color=colors[fi],
                edgecolor="white",
            )
            for bar, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        bar.get_height() + max(0.18, vmax * 0.02),
                        f"{v:.2f}" if vmax < 12 else f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=9.5,
                        fontweight="bold",
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([noise_labels.get(n, n) for n in noises_order], fontsize=10.5, fontweight="bold")
        ax.set_ylabel("MAE (objek)", fontsize=10.5)
        ax.set_title(title, fontweight="bold", fontsize=11.5, pad=6)
        ax.set_ylim(0, vmax * 1.24 + 0.5)
        if idx_p == 0:
            ax.legend(ncol=4, loc="upper right", fontsize=9.5, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Uji Ketahanan Filter terhadap Noise pada Seluruh Metode (N = 47 Foto)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.6)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_error_heatmap(
    results_df: pd.DataFrame,
    filters_order: list[str],
    noises_order: list[str],
    erosion_subset: list[tuple[int, int]],
    out_path: Path,
) -> None:
    """Grafik 3 (Kreasi #2): 3 blok heatmap vertikal (8 kolom/baris) agar angka besar & mudah dibaca di A4."""
    sub = results_df[
        results_df.apply(lambda r: (int(r["kernel"]), int(r["iterasi"])) in erosion_subset, axis=1)
    ].copy()
    sub["erosi_lbl"] = sub.apply(
        lambda r: "Tanpa" if int(r["kernel"]) == 0 else f"K{int(r['kernel'])}I{int(r['iterasi'])}",
        axis=1,
    )
    erosi_order = ["Tanpa" if k == 0 else f"K{k}I{it}" for k, it in erosion_subset]
    noise_titles = {
        "tanpa_noise": "A. Citra Bersih (Tanpa Noise)",
        "gaussian": "B. Citra dengan Gaussian Noise (σ = 25)",
        "salt_pepper": "C. Citra dengan Salt & Pepper Noise (10%)",
    }
    filter_disp = {
        "tanpa_filter": "Tanpa Filter",
        "mean": "Mean (5x5)",
        "gaussian": "Gaussian (5x5)",
        "median": "Median (5x5)",
    }

    vmax = float(np.nanpercentile(sub.groupby(["noise", "filter", "erosi_lbl"])["error_cc"].mean().values, 92))
    vmax = max(vmax, 15.0)

    fig, axes = plt.subplots(3, 1, figsize=(9.6, 8.7), dpi=150)
    im = None
    for idx_n, (ax, n_key) in enumerate(zip(axes, noises_order)):
        piv = (
            sub[sub["noise"] == n_key]
            .pivot_table(index="filter", columns="erosi_lbl", values="error_cc", aggfunc="mean")
            .reindex(index=filters_order, columns=erosi_order)
        )
        im = ax.imshow(piv.values, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=vmax)
        ax.set_xticks(np.arange(len(erosi_order)))
        ax.set_xticklabels(erosi_order, fontsize=10, fontweight="bold")
        ax.set_yticks(np.arange(len(filters_order)))
        ax.set_yticklabels([filter_disp.get(f, f) for f in filters_order], fontsize=10, fontweight="bold")
        ax.set_title(noise_titles.get(n_key, n_key), fontweight="bold", fontsize=11.2, loc="left", pad=5)
        ax.grid(False)

        for r_idx in range(piv.shape[0]):
            for c_idx in range(piv.shape[1]):
                val = piv.values[r_idx, c_idx]
                if np.isfinite(val):
                    txt_col = "white" if val > vmax * 0.62 else "#1A202C"
                    ax.text(c_idx, r_idx, f"{val:.1f}", ha="center", va="center", color=txt_col, fontsize=10, fontweight="bold")

    fig.subplots_adjust(left=0.15, right=0.88, top=0.895, bottom=0.055, hspace=0.45)
    cbar_ax = fig.add_axes([0.90, 0.09, 0.022, 0.77])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("MAE Penghitungan (objek)", fontsize=10.5)

    fig.suptitle(
        "Heatmap MAE Penghitungan Objek: Filter × Jenis Noise × Kernel/Iterasi Erosi",
        fontsize=12.6,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_erosion_tradeoff_curves(
    results_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Grafik 4 (Pertanyaan Eksplorasi #2): Kurva MAE & rata-rata deteksi vs iterasi erosi."""
    clean_df = results_df[
        (results_df["noise"] == "tanpa_noise") & (results_df["filter"] == "tanpa_filter")
    ].copy()
    mean_truth = float(clean_df.groupby("filename")["jumlah_manual"].first().mean())

    base_row = clean_df[(clean_df["kernel"] == 0) & (clean_df["iterasi"] == 0)]
    base_mae = float(base_row["error_cc"].mean())
    base_det = float(base_row["deteksi_cc"].mean())

    kernels = sorted(k for k in clean_df["kernel"].unique() if k > 0)
    colors = {3: "#2B6CB0", 5: "#D95F02", 7: "#2F855A"}
    markers = {3: "o", 5: "s", 7: "^"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.0), dpi=150)

    for k in kernels:
        sub = (
            clean_df[clean_df["kernel"] == k]
            .groupby("iterasi", as_index=False)
            .agg(mae=("error_cc", "mean"), mean_det=("deteksi_cc", "mean"))
            .sort_values("iterasi")
        )
        iters = np.concatenate(([0], sub["iterasi"].values))
        maes = np.concatenate(([base_mae], sub["mae"].values))
        dets = np.concatenate(([base_det], sub["mean_det"].values))

        ax1.plot(
            iters,
            maes,
            marker=markers.get(k, "o"),
            linewidth=2.3,
            markersize=6,
            color=colors.get(k, "#333333"),
            label=f"Kernel Elips {k}x{k}",
        )
        best_i = int(np.argmin(maes))
        offsets = {
            3: (-3.2, 3.0),
            5: (0.2, -3.1),
            7: (-4.4, -3.1),
        }
        dx, dy = offsets.get(k, (0.4, 1.8))
        ax1.annotate(
            f"Min {k}x{k}: {maes[best_i]:.2f} (It={iters[best_i]})",
            xy=(iters[best_i], maes[best_i]),
            xytext=(max(0.2, iters[best_i] + dx), maes[best_i] + dy),
            fontsize=8.8,
            fontweight="bold",
            color=colors.get(k, "#333333"),
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": colors.get(k, "#333333"), "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": colors.get(k, "#333333"), "lw": 1.2},
        )

        ax2.plot(
            iters,
            dets,
            marker=markers.get(k, "o"),
            linewidth=2.3,
            markersize=6,
            color=colors.get(k, "#333333"),
            label=f"Kernel Elips {k}x{k}",
        )

    ax1.axhline(base_mae, color="#718096", linestyle=":", linewidth=1.6, label=f"Tanpa Erosi (MAE = {base_mae:.2f})")
    ax1.set_ylim(0.0, None)
    ax1.set_title("MAE Penghitungan vs Iterasi Erosi", fontweight="bold", fontsize=11.5)
    ax1.set_xlabel("Jumlah Iterasi Erosi")
    ax1.set_ylabel("MAE (objek)")
    ax1.legend(loc="upper left", fontsize=9.2, frameon=True, framealpha=0.92)

    ax2.axhline(mean_truth, color="#C53030", linestyle="--", linewidth=1.9, label=f"Rata-rata Manual = {mean_truth:.2f}")
    ax2.set_title("Rata-rata Objek Terdeteksi vs Iterasi", fontweight="bold", fontsize=11.5)
    ax2.set_xlabel("Jumlah Iterasi Erosi")
    ax2.set_ylabel("Rata-rata Objek per Foto")
    ax2.legend(loc="lower left", fontsize=9.2, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Perbandingan Ukuran Kernel & Iterasi Erosi pada Citra Asli (N = 47)",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_area_distribution_and_method_comparison(
    area_df: pd.DataFrame,
    method_comp_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Grafik 5 (Kreasi #3 & #4): Histogram distribusi luas (sinkron 136 klaster per foto) + MAE 4 metode."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.9), dpi=150)

    sub_base = area_df[area_df["kondisi"] == "tanpa_erosi"]
    base_areas = sub_base["luas_piksel"].values
    if base_areas.size > 0:
        med_area = float(np.median(base_areas))
        cutoff = 1.5 * med_area
        clip_hi = float(np.percentile(base_areas, 97))
        shown = base_areas[base_areas <= clip_hi]
        ax1.hist(shown, bins=24, color="#3182CE", alpha=0.82, edgecolor="white")
        ax1.axvline(med_area, color="#2F855A", linestyle="--", linewidth=2.2, label=f"Median Luas = {med_area:.0f} px")
        ax1.axvline(
            cutoff,
            color="#C53030",
            linestyle="-.",
            linewidth=2.2,
            label=f"Batas 1,5× Median = {cutoff:.0f} px",
        )
        # Sinkron 100% dengan perhitungan per-foto pada CSV & laporan (136 komponen)
        n_merged_local = int(sub_base["lebih_dari_1_5x_median"].sum())
        ax1.set_title(
            f"Distribusi Luas Tanpa Erosi ({n_merged_local} klaster > 1,5× median)",
            fontweight="bold",
            fontsize=10.8,
        )
        ax1.set_xlabel("Luas Komponen (piksel, dipotong p97)")
        ax1.set_ylabel("Jumlah Komponen")
        ax1.legend(loc="upper right", fontsize=9.0, frameon=True, framealpha=0.92)

    bar_colors = ["#718096", "#DD6B20", "#2B6CB0", "#2F855A"]
    short_labels = [
        "1. Tanpa\nErosi",
        "2. Erosi\n5x5 (It=7)",
        "3. Estimasi\nLuas",
        "4. Hybrid\n5x5 + Luas",
    ]
    x = np.arange(len(method_comp_df))
    bars = ax2.bar(
        x,
        method_comp_df["MAE"].values,
        color=bar_colors[: len(method_comp_df)],
        width=0.56,
        edgecolor="white",
    )
    for bar, v in zip(bars, method_comp_df["MAE"].values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.22,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels[: len(method_comp_df)], fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("MAE (objek)")
    ax2.set_ylim(0, float(method_comp_df["MAE"].max()) * 1.22 + 0.6)
    ax2.set_title("Perbandingan MAE 4 Metode Utama (N = 47)", fontweight="bold", fontsize=10.8)

    fig.suptitle(
        "Distribusi Luas Objek & Perbandingan Metode Erosi vs Estimasi Luas",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _boxes_overlap(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int], pad: int = 4) -> bool:
    return not (
        b1[2] + pad < b2[0]
        or b1[0] - pad > b2[2]
        or b1[3] + pad < b2[1]
        or b1[1] - pad > b2[3]
    )


def build_annotated_canvas(
    bgr: np.ndarray,
    labels: np.ndarray,
    header_text: str,
    comp_counts: list[int] | None = None,
    show_header: bool = True,
    pad_crop: int = 150,
    border: int = 100,
    font_scale: float = 0.56,
) -> np.ndarray:
    """Membentuk kanvas beranotasi warna label per objek & nomor bebas-overlap (opsional tag klaster xK)."""
    n_obj = int(labels.max())
    colored = bgr.copy()

    label_palette = [
        (40, 120, 235),
        (235, 110, 40),
        (50, 185, 95),
        (205, 65, 205),
        (35, 185, 225),
        (220, 175, 40),
        (140, 80, 230),
        (75, 155, 195),
    ]

    if n_obj > 0:
        overlay = colored.copy()
        for obj_id in range(1, n_obj + 1):
            col = label_palette[(obj_id - 1) % len(label_palette)]
            overlay[labels == obj_id] = col
        colored = cv2.addWeighted(overlay, 0.42, colored, 0.58, 0.0)

    mask = labels > 0
    ys, xs = np.where(mask)
    h, w = colored.shape[:2]
    if ys.size > 0:
        y1 = max(0, int(ys.min()) - pad_crop)
        y2 = min(h, int(ys.max()) + pad_crop)
        x1 = max(0, int(xs.min()) - pad_crop)
        x2 = min(w, int(xs.max()) + pad_crop)
    else:
        y1, y2, x1, x2 = 0, h, 0, w

    crop = colored[y1:y2, x1:x2].copy()
    mask_crop = mask[y1:y2, x1:x2]

    ch, cw = crop.shape[:2]
    scale = max(1.0, 980.0 / max(ch, cw))
    if scale > 1.01:
        crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_CUBIC)
        mask_crop = cv2.resize(
            mask_crop.astype(np.uint8), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST
        ).astype(bool)

    top_bar = 48 if show_header else 0
    canvas = cv2.copyMakeBorder(
        crop, border + top_bar, border, border, border, cv2.BORDER_CONSTANT, value=(248, 248, 248)
    )
    mask_pad = np.pad(
        mask_crop, ((border + top_bar, border), (border, border)), mode="constant", constant_values=False
    )
    avoid_mask = ndimage.binary_dilation(mask_pad, iterations=10)
    ch_c, cw_c = canvas.shape[:2]

    if show_header and header_text:
        t_scale = 0.62
        while cv2.getTextSize(header_text, cv2.FONT_HERSHEY_SIMPLEX, t_scale, 2)[0][0] > cw_c - 32 and t_scale > 0.34:
            t_scale -= 0.04
        cv2.putText(canvas, header_text, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, t_scale, (20, 20, 20), 2, cv2.LINE_AA)

    centers = ndimage.center_of_mass(labels > 0, labels, range(1, n_obj + 1)) if n_obj > 0 else []
    pts = []
    for obj_id, center in enumerate(centers, start=1):
        if np.isfinite(center[0]) and np.isfinite(center[1]):
            px = int(round((center[1] - x1) * scale)) + border
            py = int(round((center[0] - y1) * scale)) + border + top_bar
            est_k = comp_counts[obj_id - 1] if (comp_counts is not None and obj_id - 1 < len(comp_counts)) else 1
            pts.append((obj_id, px, py, est_k))

    cx_all = float(np.mean([p[1] for p in pts])) if pts else cw_c / 2.0
    cy_all = float(np.mean([p[2] for p in pts])) if pts else ch_c / 2.0

    placed_boxes: list[tuple[int, int, int, int]] = []
    dot_boxes = [(px - 6, py - 6, px + 6, py + 6) for _, px, py, _ in pts]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2

    placements = []
    for obj_id, px, py, est_k in pts:
        lbl_str = f"{obj_id}(x{est_k})" if est_k > 1 else str(obj_id)
        (tw, th), _ = cv2.getTextSize(lbl_str, font, font_scale, thickness)
        bw, bh = tw + 12, th + 10
        base_angle = np.arctan2(py - cy_all, px - cx_all)
        best_box = None

        for strict_mask in (True, False):
            if best_box is not None:
                break
            for radius in range(28, 390, 14):
                if best_box is not None:
                    break
                for deg_off in [
                    0, 18, -18, 36, -36, 54, -54, 72, -72, 90, -90,
                    115, -115, 140, -140, 165, -165, 180,
                ]:
                    ang = base_angle + np.deg2rad(deg_off)
                    bx_c = int(round(px + radius * np.cos(ang)))
                    by_c = int(round(py + radius * np.sin(ang)))
                    xl, yt = bx_c - bw // 2, by_c - bh // 2
                    xr, yb = xl + bw, yt + bh
                    if xl < 6 or yt < top_bar + 4 or xr > cw_c - 6 or yb > ch_c - 6:
                        continue
                    cand = (xl, yt, xr, yb)
                    if any(_boxes_overlap(cand, ob, pad=4) for ob in placed_boxes):
                        continue
                    if any(_boxes_overlap(cand, db, pad=3) for db in dot_boxes):
                        continue
                    if strict_mask and np.any(avoid_mask[yt:yb, xl:xr]):
                        continue
                    best_box = cand
                    break

        if best_box is None:
            best_box = (px + 10, py - bh // 2, px + 10 + bw, py + bh // 2)
        placed_boxes.append(best_box)
        col = (20, 80, 210) if est_k > 1 else label_palette[(obj_id - 1) % len(label_palette)]
        placements.append((lbl_str, est_k, (px, py), best_box, col))

    for _, _, (px, py), (xl, yt, xr, yb), col in placements:
        lx = int(np.clip(px, xl, xr))
        ly = int(np.clip(py, yt, yb))
        cv2.line(canvas, (px, py), (lx, ly), (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(canvas, (px, py), (lx, ly), col, 2, cv2.LINE_AA)

    for _, _, (px, py), _, col in placements:
        cv2.circle(canvas, (px, py), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 4, col, -1, cv2.LINE_AA)

    for lbl_str, est_k, _, (xl, yt, xr, yb), col in placements:
        (tw, th), _ = cv2.getTextSize(lbl_str, font, font_scale, thickness)
        bg_fill = (210, 232, 255) if est_k > 1 else (255, 255, 240)
        cv2.rectangle(canvas, (xl, yt), (xr, yb), bg_fill, -1)
        cv2.rectangle(canvas, (xl, yt), (xr, yb), col, 2)
        tx = xl + (xr - xl - tw) // 2
        ty = yt + (yb - yt + th) // 2 - 1
        cv2.putText(canvas, lbl_str, (tx, ty), font, font_scale, (20, 20, 20), thickness, cv2.LINE_AA)

    return canvas


def render_annotated_image(
    bgr: np.ndarray,
    labels: np.ndarray,
    header_text: str,
    out_path: Path,
    comp_counts: list[int] | None = None,
) -> None:
    """Kreasi #1: Simpan gambar beranotasi bebas-overlap untuk tiap foto."""
    canvas = build_annotated_canvas(bgr=bgr, labels=labels, header_text=header_text, comp_counts=comp_counts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _tight_crop_bounds(mask: np.ndarray, pad: int = 120) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    h, w = mask.shape[:2]
    if ys.size == 0:
        return 0, h, 0, w
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(h, int(ys.max()) + pad)
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(w, int(xs.max()) + pad)
    return y1, y2, x1, x2


def plot_image_pipeline_stages(
    records: list[PhotoRecord],
    erosion_kernel: int,
    erosion_iterations: int,
    kernel_shape: str,
    min_area: int,
    out_grafik_path: Path,
    tahapan_dir: Path,
) -> None:
    """Grafik 6 + berkas satuan: Foto Asli -> Grayscale -> Mask Otsu -> Fill Holes -> Erosi 5x5."""
    by_name = {r.filename: r for r in records}
    preferred_names = ["foto_01.jpg", "foto_18.jpg", "foto_47.jpg"]
    picks = [by_name[nm] for nm in preferred_names if nm in by_name]
    if len(picks) < 3:
        sorted_rec = sorted(records, key=lambda r: r.jumlah_manual)
        n = len(sorted_rec)
        pick_idx = [0, n // 2, n - 1] if n >= 3 else list(range(n))
        picks = [sorted_rec[i] for i in pick_idx]

    tahapan_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(picks), 5, figsize=(11.5, 2.75 * len(picks)), dpi=150)
    if len(picks) == 1:
        axes = np.expand_dims(axes, axis=0)

    col_headers = ["Foto Asli", "Grayscale (Flat-Field)", "Mask Threshold Otsu", "Fill Holes", f"Erosi {erosion_kernel}x{erosion_kernel} (It={erosion_iterations})"]

    for row_i, rec in enumerate(picks):
        t_otsu = otsu_numpy(rec.gray)
        mask_raw = (rec.gray < t_otsu).astype(np.uint8)
        mask_filled = ndimage.binary_fill_holes(mask_raw > 0).astype(np.uint8)

        lbl_ero, cnt_ero, _ = erode_and_label(
            mask_filled,
            kernel_size=erosion_kernel,
            iterations=erosion_iterations,
            min_area=min_area,
            kernel_shape=kernel_shape,
            return_labels=True,
        )
        mask_ero = (lbl_ero > 0).astype(np.uint8) if lbl_ero is not None else np.zeros_like(mask_filled)
        _, cnt_raw, _ = erode_and_label(mask_filled, 0, 0, min_area=min_area, kernel_shape=kernel_shape)

        stem = Path(rec.filename).stem
        cv2.imwrite(str(tahapan_dir / f"{stem}_01_grayscale.png"), rec.gray)
        cv2.imwrite(str(tahapan_dir / f"{stem}_02_mask_threshold_otsu.png"), mask_raw * 255)
        cv2.imwrite(str(tahapan_dir / f"{stem}_03_mask_fill_holes.png"), mask_filled * 255)
        cv2.imwrite(str(tahapan_dir / f"{stem}_04_mask_erosi_K{erosion_kernel}I{erosion_iterations}.png"), mask_ero * 255)

        y1, y2, x1, x2 = _tight_crop_bounds(mask_filled, pad=90)
        rgb_crop = cv2.cvtColor(rec.bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        panels = [
            (rgb_crop, None, f"{rec.filename} ({rec.jumlah_manual} biji)"),
            (rec.gray[y1:y2, x1:x2], "gray", f"Otsu T = {t_otsu}"),
            (mask_raw[y1:y2, x1:x2] * 255, "gray", "Biner Mentah"),
            (mask_filled[y1:y2, x1:x2] * 255, "gray", f"Tanpa Erosi: {cnt_raw}"),
            (mask_ero[y1:y2, x1:x2] * 255, "gray", f"Terdeteksi: {cnt_ero}"),
        ]
        for col_j, (im_arr, cmap, sub_lbl) in enumerate(panels):
            ax = axes[row_i, col_j]
            if cmap is None:
                ax.imshow(im_arr)
            else:
                ax.imshow(im_arr, cmap=cmap, vmin=0, vmax=255)
            title = f"{col_headers[col_j]}\n{sub_lbl}" if row_i == 0 else sub_lbl
            ax.set_title(title, fontsize=9.8, fontweight="bold", pad=4)
            ax.axis("off")

    fig.suptitle(
        "Tahapan Pengolahan Citra: Foto Asli → Grayscale → Mask Otsu → Fill Holes → Erosi 5×5",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=1.2, w_pad=0.5)
    out_grafik_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_grafik_path, dpi=150)
    plt.close(fig)


def plot_noise_filter_mask_matrix(
    records: list[PhotoRecord],
    gaussian_sigma: float,
    sp_density: float,
    mean_ksize: int,
    gaussian_ksize: int,
    gaussian_filter_sigma: float,
    median_ksize: int,
    min_area: int,
    out_path: Path,
    seed: int = 42,
) -> None:
    """Grafik 7: Matriks visual 2x4 Mask Threshold pada citra bernoise (font besar & rapi untuk A4)."""
    sorted_rec = sorted(records, key=lambda r: r.jumlah_manual)
    rec = sorted_rec[len(sorted_rec) // 2]
    base_mask, _ = segment_binary(rec.gray, fill_holes=True)
    y1, y2, x1, x2 = _tight_crop_bounds(base_mask, pad=100)

    noises = [
        ("gaussian", f"Gaussian\n(σ={int(gaussian_sigma)})"),
        ("salt_pepper", f"Salt & Pepper\n({int(sp_density*100)}%)"),
    ]
    filters = [
        ("tanpa_filter", "Tanpa Filter"),
        ("mean", f"Mean ({mean_ksize}x{mean_ksize})"),
        ("gaussian", f"Gaussian ({gaussian_ksize}x{gaussian_ksize})"),
        ("median", f"Median ({median_ksize}x{median_ksize})"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(11.2, 6.1), dpi=150)
    for r_i, (n_key, n_lbl) in enumerate(noises):
        noisy = add_noise(rec.gray, n_key, gaussian_sigma=gaussian_sigma, sp_density=sp_density, seed=seed)
        for c_j, (f_key, f_lbl) in enumerate(filters):
            filt = apply_filter(
                noisy,
                f_key,
                mean_ksize=mean_ksize,
                gaussian_ksize=gaussian_ksize,
                gaussian_sigma=gaussian_filter_sigma,
                median_ksize=median_ksize,
            )
            mask_bin, t_val = segment_binary(filt, fill_holes=True)
            _, n_raw, _ = erode_and_label(mask_bin, 0, 0, min_area=1)
            _, n_clean, _ = erode_and_label(mask_bin, 0, 0, min_area=min_area)

            ax = axes[r_i, c_j]
            ax.imshow(mask_bin[y1:y2, x1:x2] * 255, cmap="gray", vmin=0, vmax=255)
            sub_txt = f"T={t_val} | raw={n_raw:,}".replace(",", ".")
            title = f"{f_lbl}\n{sub_txt}" if r_i == 0 else sub_txt
            ax.set_title(title, fontsize=9.8, fontweight="bold", pad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c_j == 0:
                ax.set_ylabel(n_lbl, fontsize=10.5, fontweight="bold", rotation=90, labelpad=8)

    fig.suptitle(
        f"Matriks Visual Mask Threshold Setelah Filtering — Sampel {rec.filename} ({rec.jumlah_manual} biji)",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93], h_pad=1.2, w_pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_four_method_comparison(
    art: dict,
    erosion_kernel: int,
    erosion_iterations: int,
    hybrid_kernel: int,
    hybrid_iterations: int,
    out_path: Path,
) -> None:
    """Grafik 8 & 9: Panel perbandingan 2x2 tanpa header dobel, margin rapat, & font label besar."""
    rec: PhotoRecord = art["record"]
    truth = rec.jumlah_manual
    c_base = art["c_base"]
    c_ero = art["c_ero"]
    est_base = art["est_base"]
    est_hyb = art["est_hyb"]

    # Font nomor lebih besar pada panel 2x2 agar terbaca jelas di halaman A4
    f_sc = 0.86 if truth <= 20 else 0.72
    panels = [
        (
            build_annotated_canvas(
                rec.bgr, art["labels_base"], "", comp_counts=None,
                show_header=False, pad_crop=68, border=54, font_scale=f_sc,
            ),
            f"1. Tanpa Erosi (Baseline)\nTerdeteksi = {c_base}  |  Error = {abs(c_base - truth)}",
        ),
        (
            build_annotated_canvas(
                rec.bgr, art["labels_ero"], "", comp_counts=None,
                show_header=False, pad_crop=68, border=54, font_scale=f_sc,
            ),
            f"2. Erosi Optimal ({erosion_kernel}x{erosion_kernel}, It={erosion_iterations})\nTerdeteksi = {c_ero}  |  Error = {abs(c_ero - truth)}",
        ),
        (
            build_annotated_canvas(
                rec.bgr, art["labels_base"], "", comp_counts=art["counts_base_est"],
                show_header=False, pad_crop=68, border=54, font_scale=f_sc,
            ),
            f"3. Estimasi Luas (>1,5× Median)\nTerdeteksi = {est_base}  |  Error = {abs(est_base - truth)}",
        ),
        (
            build_annotated_canvas(
                rec.bgr, art["labels_hyb"], "", comp_counts=art["counts_hyb_est"],
                show_header=False, pad_crop=68, border=54, font_scale=f_sc,
            ),
            f"4. Hybrid ({hybrid_kernel}x{hybrid_kernel} It={hybrid_iterations} + Estimasi Luas)\nTerdeteksi = {est_hyb}  |  Error = {abs(est_hyb - truth)}",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 11.6), dpi=150)
    for ax, (canvas_bgr, title) in zip(axes.ravel(), panels):
        ax.imshow(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11.4, fontweight="bold", pad=8)
        ax.axis("off")

    fig.suptitle(
        f"Perbandingan 4 Metode pada {rec.filename} (Manual = {truth} biji)  |  Tag '(xK)' = Estimasi Klaster",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945], h_pad=1.9, w_pad=0.7)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_batch_and_flatfield_evaluation(
    records: list[PhotoRecord],
    batch_summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Grafik 10: Tata letak 2 baris (Atas: 2 mask Flat-Field; Bawah: grafik MAE per Batch selebar penuh A4)."""
    b2_recs = [r for r in records if r.batch == "batch_02"]
    sample_rec = next((r for r in b2_recs if r.filename == "foto_47.jpg"), b2_recs[-1] if b2_recs else records[-1])

    t_raw = otsu_numpy(sample_rec.gray_raw)
    mask_raw = (sample_rec.gray_raw < t_raw).astype(np.uint8) * 255
    mask_ff, t_ff = segment_binary(sample_rec.gray, fill_holes=True, exclude_border=True)

    fig = plt.figure(figsize=(9.8, 9.2), dpi=150)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.34, wspace=0.14)

    ax_raw = fig.add_subplot(gs[0, 0])
    ax_raw.imshow(mask_raw, cmap="gray", vmin=0, vmax=255)
    ax_raw.set_title(
        f"Sebelum Flat-Field ({sample_rec.filename})\nOtsu Mentah T={t_raw}: Sudut Gelap Masuk Objek",
        fontsize=10.5,
        fontweight="bold",
        color="#C53030",
        pad=6,
    )
    ax_raw.axis("off")

    ax_ff = fig.add_subplot(gs[0, 1])
    ax_ff.imshow(mask_ff * 255, cmap="gray", vmin=0, vmax=255)
    ax_ff.set_title(
        f"Sesudah Flat-Field ({sample_rec.filename})\nOtsu Normalisasi T={t_ff}: Latar Bersih Total",
        fontsize=10.5,
        fontweight="bold",
        color="#2F855A",
        pad=6,
    )
    ax_ff.axis("off")

    ax_bar = fig.add_subplot(gs[1, :])
    batch_labels_map = {
        "batch_01": "Batch 1 (27 Foto, Klaster Rapat)",
        "batch_02": "Batch 2 (20 Foto, Flash HP)",
        "gabungan": "Gabungan (47 Foto)",
    }
    x = np.arange(len(batch_summary_df))
    width = 0.19
    series = [
        ("MAE_tanpa_erosi", "Tanpa Erosi (K=0)", "#718096"),
        ("MAE_erosi_optimal", "Erosi Optimal (5x5)", "#DD6B20"),
        ("MAE_estimasi_luas", "Estimasi Luas", "#2B6CB0"),
        ("MAE_hybrid", "Hybrid (5x5 + Luas)", "#2F855A"),
    ]
    max_y = 1.0
    for si, (col_key, lbl, col_hex) in enumerate(series):
        vals = batch_summary_df[col_key].values
        max_y = max(max_y, float(np.nanmax(vals)))
        bars = ax_bar.bar(x + (si - 1.5) * width, vals, width=width, label=lbl, color=col_hex, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.22,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([batch_labels_map.get(b, b) for b in batch_summary_df["batch"].values], fontsize=10.2, fontweight="bold")
    ax_bar.set_ylabel("MAE (objek)", fontsize=10.5)
    ax_bar.set_ylim(0, max_y * 1.24 + 0.6)
    ax_bar.set_title("Perbandingan MAE 4 Metode per Batch (Batch 1, Batch 2, dan Gabungan)", fontsize=11.2, fontweight="bold", pad=6)
    ax_bar.legend(ncol=4, fontsize=9.2, loc="upper right", frameon=True, framealpha=0.95)

    fig.suptitle(
        "Perbaikan Pencahayaan Flash (Flat-Field) & Evaluasi MAE per Batch",
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.865, bottom=0.065)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pipeline_diagram(out_path: Path) -> None:
    """Diagram alur 5 tahap pipeline (wajib sesuai Outline Bagian 3)."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11.2, 2.75), dpi=180)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 26)
    ax.axis("off")

    stages = [
        (
            "1. Akuisisi",
            "50 foto HP (Batch 1\n& 2) di kertas HVS +\ncatatan manual CSV",
            "#1F3864",
            "#EDF2F7",
        ),
        (
            "2. Validasi &\nPembersihan",
            "Buang 3 foto <10 biji\n(47 valid, 2,25 MB)\n& cek ukuran/file",
            "#2B6CB0",
            "#EBF8FF",
        ),
        (
            "3. Pemrosesan",
            "Grayscale, Flat-Field,\nFilter 5x5, Otsu,\nErosi 5x5 & Luas",
            "#DD6B20",
            "#FFFAF0",
        ),
        (
            "4. Analisis",
            "Uji 3 noise x 4 filter,\nsweep 3x3/5x5/7x7,\nhitung MAE & batch",
            "#2F855A",
            "#F0FFF4",
        ),
        (
            "5. Visualisasi &\nSimpan",
            "9 CSV data_olahan/,\n11 grafik, 12 tahap,\n47 anotasi hasil/",
            "#6B46C1",
            "#FAF5FF",
        ),
    ]

    box_w = 17.0
    gap = 3.2
    start_x = 1.2
    box_y = 2.6
    box_h = 19.2

    for idx, (title, body, edge_c, fill_c) in enumerate(stages):
        x = start_x + idx * (box_w + gap)
        card = FancyBboxPatch(
            (x, box_y),
            box_w,
            box_h,
            boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=fill_c,
            edgecolor=edge_c,
            linewidth=1.8,
        )
        ax.add_patch(card)

        header_h = 6.2
        header = FancyBboxPatch(
            (x, box_y + box_h - header_h),
            box_w,
            header_h,
            boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=edge_c,
            edgecolor=edge_c,
            linewidth=1.2,
        )
        ax.add_patch(header)

        ax.text(
            x + box_w / 2.0,
            box_y + box_h - header_h / 2.0,
            title,
            ha="center",
            va="center",
            color="white",
            fontsize=9.3,
            fontweight="bold",
            linespacing=1.1,
        )
        ax.text(
            x + box_w / 2.0,
            box_y + (box_h - header_h) / 2.0 - 0.2,
            body,
            ha="center",
            va="center",
            color="#1A202C",
            fontsize=8.4,
            linespacing=1.28,
        )

        if idx < len(stages) - 1:
            ax.annotate(
                "",
                xy=(x + box_w + gap - 0.45, box_y + box_h / 2.0),
                xytext=(x + box_w + 0.45, box_y + box_h / 2.0),
                arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=2.0, mutation_scale=14),
            )

    ax.text(
        50.0,
        24.6,
        "Diagram Alur 5 Tahap Pipeline Penghitungan Biji Kacang Hijau (proyek_kel1-17_15_06)",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color="#1A202C",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

