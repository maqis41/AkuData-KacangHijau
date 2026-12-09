"""Alat bantu verifikasi manual bebas-overlap untuk foto tambahan (misal Batch 2 / 20 foto baru).

Penggunaan dari folder proyek (`proyek_kacang_hijau/`):
    python tools/verifikasi_foto_baru.py <folder_foto_baru> --out <folder_preview> --batch batch_02

Alat ini HANYA membuat gambar pratinjau bernomor bebas-overlap dan template CSV
agar verifikasi manual cepat dan akurat. Setelah angka manual diverifikasi,
pindahkan foto lolos (10-50 objek) ke `data/images/` (melanjutkan nomor urut
`foto_28.jpg`, dst.), tambahkan barisnya ke `data/jumlah_manual.csv` dan
`data/log_validasi_dataset.csv`, lalu jalankan ulang `python main.py`.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage


def normalize_illumination_flatfield(gray: np.ndarray) -> np.ndarray:
    """Koreksi iluminasi tidak merata / vignetting flash memakai morphological closing (klasik)."""
    h, w = gray.shape
    small = cv2.resize(gray, (max(16, w // 8), max(16, h // 8)), interpolation=cv2.INTER_AREA)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, se)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=7)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_CUBIC)
    norm = (gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 220.0
    return np.clip(norm, 0, 255).astype(np.uint8)


def detect_bean_centers_helper(gray: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Deteksi titik bantu sementara (khusus preview hitung manual, bukan pipeline utama)."""
    norm = normalize_illumination_flatfield(gray)
    t_otsu, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = ndimage.binary_fill_holes(norm < int(t_otsu))

    labels0, n0 = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if n0 == 0:
        return mask, []

    # Buang artefak sangat kecil dan bayangan tepi bingkai yang menyentuh border gambar
    border_mask = np.zeros_like(mask, dtype=bool)
    border_mask[0, :] = border_mask[-1, :] = border_mask[:, 0] = border_mask[:, -1] = True
    border_ids = set(np.unique(labels0[border_mask])) - {0}

    areas0 = np.bincount(labels0.ravel())[1:]
    valid0 = [
        lbl_id
        for lbl_id, area in enumerate(areas0, start=1)
        if area >= 350 and lbl_id not in border_ids
    ]
    if not valid0:
        return np.zeros_like(mask, dtype=bool), []
    mask = np.isin(labels0, valid0)

    # Estimasi radius biji adaptif agar akurat pada foto dekat maupun jauh
    valid_areas = np.array([areas0[i - 1] for i in valid0], dtype=np.float64)
    med_area = float(np.median(valid_areas))
    r_est = float(np.sqrt(med_area / np.pi))

    dist = ndimage.distance_transform_edt(mask)
    dist_s = ndimage.gaussian_filter(dist, sigma=max(2.0, r_est * 0.12))
    win = int(max(15, round(r_est * 0.95))) | 1
    min_dist = max(6.0, r_est * 0.32)
    local_max = (dist_s == ndimage.maximum_filter(dist_s, size=win)) & mask & (dist_s >= min_dist)
    lbl_m, n_m = ndimage.label(local_max)
    centers: list[tuple[int, int]] = []
    if n_m > 0:
        coms = ndimage.center_of_mass(local_max, lbl_m, range(1, n_m + 1))
        for y, x in coms:
            if np.isfinite(y) and np.isfinite(x):
                centers.append((int(round(x)), int(round(y))))
    centers.sort(key=lambda pt: (pt[1] // 60, pt[0]))
    return mask, centers


def _boxes_overlap(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int], pad: int = 4) -> bool:
    return not (
        b1[2] + pad < b2[0]
        or b1[0] - pad > b2[2]
        or b1[3] + pad < b2[1]
        or b1[1] - pad > b2[3]
    )


def render_non_overlapping(
    bgr: np.ndarray, mask: np.ndarray, centers: list[tuple[int, int]], title_prefix: str
) -> np.ndarray:
    ys, xs = np.where(mask)
    h, w = bgr.shape[:2]
    if ys.size == 0:
        y1, y2, x1, x2 = 0, h, 0, w
    else:
        pad_crop = 170
        y1 = max(0, int(ys.min()) - pad_crop)
        y2 = min(h, int(ys.max()) + pad_crop)
        x1 = max(0, int(xs.min()) - pad_crop)
        x2 = min(w, int(xs.max()) + pad_crop)

    crop = bgr[y1:y2, x1:x2].copy()
    mask_crop = mask[y1:y2, x1:x2]

    target_min = 1050
    ch, cw = crop.shape[:2]
    scale = max(1.0, target_min / max(ch, cw))
    if scale > 1.01:
        crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_CUBIC)
        mask_crop = cv2.resize(
            mask_crop.astype(np.uint8), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST
        ).astype(bool)

    border = 105
    top_bar = 48
    canvas = cv2.copyMakeBorder(
        crop, border + top_bar, border, border, border, cv2.BORDER_CONSTANT, value=(248, 248, 248)
    )
    mask_pad = np.pad(
        mask_crop, ((border + top_bar, border), (border, border)), mode="constant", constant_values=False
    )
    avoid_mask = ndimage.binary_dilation(mask_pad, iterations=12)

    ch_c, cw_c = canvas.shape[:2]
    pts = [
        (int(round((x - x1) * scale)) + border, int(round((y - y1) * scale)) + border + top_bar)
        for (x, y) in centers
    ]
    cx_all = float(np.mean([p[0] for p in pts])) if pts else cw_c / 2
    cy_all = float(np.mean([p[1] for p in pts])) if pts else ch_c / 2

    title_str = f"{title_prefix} | Titik awal: {len(pts)}"
    t_scale = 0.72
    while cv2.getTextSize(title_str, cv2.FONT_HERSHEY_SIMPLEX, t_scale, 2)[0][0] > cw_c - 36 and t_scale > 0.42:
        t_scale -= 0.04
    cv2.putText(canvas, title_str, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, t_scale, (20, 20, 20), 2, cv2.LINE_AA)

    placed_boxes: list[tuple[int, int, int, int]] = []
    dot_boxes = [(px - 7, py - 7, px + 7, py + 7) for (px, py) in pts]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62
    thickness = 2
    palette = [
        (0, 0, 220),
        (200, 60, 0),
        (0, 140, 0),
        (180, 0, 180),
        (0, 120, 220),
        (160, 100, 0),
    ]

    placements = []
    for idx, (px, py) in enumerate(pts, start=1):
        label = str(idx)
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
        bw, bh = tw + 12, th + 10
        base_angle = np.arctan2(py - cy_all, px - cx_all)
        best_box = None

        for strict_mask in (True, False):
            if best_box is not None:
                break
            for radius in range(28, 420, 14):
                if best_box is not None:
                    break
                for deg_off in [
                    0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75,
                    90, -90, 110, -110, 135, -135, 160, -160, 180,
                ]:
                    ang = base_angle + np.deg2rad(deg_off)
                    bx_c = int(round(px + radius * np.cos(ang)))
                    by_c = int(round(py + radius * np.sin(ang)))
                    x_l, y_t = bx_c - bw // 2, by_c - bh // 2
                    x_r, y_b = x_l + bw, y_t + bh
                    if x_l < 8 or y_t < top_bar + 4 or x_r > cw_c - 8 or y_b > ch_c - 8:
                        continue
                    cand = (x_l, y_t, x_r, y_b)
                    if any(_boxes_overlap(cand, ob, pad=5) for ob in placed_boxes):
                        continue
                    if any(_boxes_overlap(cand, db, pad=3) for db in dot_boxes):
                        continue
                    if strict_mask and np.any(avoid_mask[y_t:y_b, x_l:x_r]):
                        continue
                    best_box = cand
                    break

        if best_box is None:
            best_box = (px + 12, py - bh // 2, px + 12 + bw, py + bh // 2)
        placed_boxes.append(best_box)
        placements.append((idx, (px, py), best_box, palette[(idx - 1) % len(palette)]))

    for _, (px, py), (xl, yt, xr, yb), col in placements:
        lx = int(np.clip(px, xl, xr))
        ly = int(np.clip(py, yt, yb))
        cv2.line(canvas, (px, py), (lx, ly), (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(canvas, (px, py), (lx, ly), col, 1, cv2.LINE_AA)

    for _, (px, py), _, col in placements:
        cv2.circle(canvas, (px, py), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 4, col, -1, cv2.LINE_AA)

    for idx, _, (xl, yt, xr, yb), col in placements:
        label = str(idx)
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
        cv2.rectangle(canvas, (xl, yt), (xr, yb), (255, 255, 235), -1)
        cv2.rectangle(canvas, (xl, yt), (xr, yb), col, 2)
        tx = xl + (xr - xl - tw) // 2
        ty = yt + (yb - yt + th) // 2 - 1
        cv2.putText(canvas, label, (tx, ty), font, font_scale, (15, 15, 15), thickness, cv2.LINE_AA)

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Buat gambar bantu verifikasi manual bebas-overlap.")
    parser.add_argument("src_dir", type=Path, help="Folder berisi foto baru (.jpg/.jpeg/.png)")
    parser.add_argument("--out", type=Path, default=Path("preview_verifikasi"), help="Folder output gambar bantu")
    parser.add_argument("--batch", type=str, default="batch_02", help="Label batch (misal batch_02)")
    parser.add_argument(
        "--glob",
        type=str,
        default="*",
        help="Filter pola nama file (opsional, misal 'foto_2[89].jpg' atau 'foto_[234]*.jpg')",
    )
    parser.add_argument("--start-num", type=int, default=None, help="Filter nomor minimal pada nama foto_NN.jpg")
    args = parser.parse_args()

    if not args.src_dir.exists() or not args.src_dir.is_dir():
        print(f"[ERROR] Folder sumber tidak ditemukan: {args.src_dir}")
        sys.exit(1)

    imgs = sorted(
        [p for p in args.src_dir.glob(args.glob) if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    )
    if args.start_num is not None:
        filtered_imgs = []
        for p in imgs:
            m = re.search(r"(\d+)$", p.stem)
            if m and int(m.group(1)) >= args.start_num:
                filtered_imgs.append(p)
        imgs = filtered_imgs
    if not imgs:
        print(f"[ERROR] Tidak ada file gambar (.jpg/.jpeg/.png) di: {args.src_dir}")
        sys.exit(1)

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, p in enumerate(imgs, start=1):
        bgr = cv2.imread(str(p))
        if bgr is None:
            print(f"[PERINGATAN] Gagal membaca gambar (dilewati): {p.name}")
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mask, centers = detect_bean_centers_helper(gray)
        safe_slug = re.sub(r"[^a-zA-Z0-9]+", "_", p.stem).strip("_")[:24]
        out_name = f"cek_{idx:02d}_{safe_slug}.png"
        canvas = render_non_overlapping(bgr, mask, centers, f"#{idx:02d} ({p.name[:26]})")
        cv2.imwrite(str(args.out / out_name), canvas)
        rows.append(
            {
                "no": f"{idx:02d}",
                "batch": args.batch,
                "source_filename": p.name,
                "file_cek": out_name,
                "titik_awal": len(centers),
                "jumlah_manual": "",
                "layak_ya_tidak": "",
                "catatan": "",
            }
        )
        print(f"  [{idx:02d}/{len(imgs):02d}] {p.name} -> titik awal: {len(centers)}")

    csv_path = args.out / f"tabel_verifikasi_{args.batch}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "no", "batch", "source_filename", "file_cek",
                "titik_awal", "jumlah_manual", "layak_ya_tidak", "catatan",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"\n[SELESAI] {len(rows)} gambar bantu & template CSV tersimpan di: {args.out}")


if __name__ == "__main__":
    main()
