"""Tahap 3: Pemrosesan citra digital klasik (noise, filter, Otsu manual, erosi, ndimage.label, estimasi luas)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

CONNECTIVITY_8 = np.ones((3, 3), dtype=bool)


def add_noise(
    gray: np.ndarray,
    noise_type: str,
    gaussian_sigma: float = 25.0,
    sp_density: float = 0.05,
    seed: int = 42,
) -> np.ndarray:
    """Menyuntikkan noise sintetis pada citra grayscale secara deterministik."""
    if noise_type == "tanpa_noise":
        return gray.copy()

    rng = np.random.default_rng(seed)
    arr = gray.astype(np.float32)

    if noise_type == "gaussian":
        noisy = arr + rng.normal(0.0, gaussian_sigma, arr.shape).astype(np.float32)
    elif noise_type == "salt_pepper":
        noisy = arr.copy()
        half = sp_density / 2.0
        rand_map = rng.random(arr.shape)
        noisy[rand_map < half] = 0.0
        noisy[rand_map > 1.0 - half] = 255.0
    else:
        raise ValueError(f"Jenis noise tidak dikenal: {noise_type}")

    return np.clip(noisy, 0, 255).astype(np.uint8)


def apply_filter(
    gray: np.ndarray,
    filter_name: str,
    mean_ksize: int = 5,
    gaussian_ksize: int = 5,
    gaussian_sigma: float = 1.5,
    median_ksize: int = 5,
) -> np.ndarray:
    """Menerapkan filter spasial klasik: tanpa_filter, mean, gaussian, atau median."""
    if filter_name == "tanpa_filter":
        return gray.copy()
    if filter_name == "mean":
        return cv2.blur(gray, (mean_ksize, mean_ksize))
    if filter_name == "gaussian":
        return cv2.GaussianBlur(gray, (gaussian_ksize, gaussian_ksize), gaussian_sigma)
    if filter_name == "median":
        return cv2.medianBlur(gray, median_ksize)
    raise ValueError(f"Jenis filter tidak dikenal: {filter_name}")


def otsu_numpy(gray: np.ndarray) -> int:
    """Menghitung ambang Otsu secara mandiri menggunakan NumPy (maksimasi between-class variance)."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(gray.size)
    bins = np.arange(256, dtype=np.float64)
    sum_total = float(np.dot(bins, hist))

    weight_bg = 0.0
    sum_bg = 0.0
    best_var = -1.0
    best_t = 0

    for t in range(256):
        weight_bg += hist[t]
        sum_bg += t * hist[t]
        weight_fg = total - weight_bg
        if weight_bg <= 0.0 or weight_fg <= 0.0:
            continue
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        between_var = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if between_var > best_var:
            best_var = between_var
            best_t = t

    return int(best_t)


def normalize_illumination_flatfield(gray: np.ndarray) -> np.ndarray:
    """Koreksi iluminasi tidak merata / flash vignetting berbasis morphological closing (klasik).

    Estimasi permukaan latar dilakukan pada skala 1/8 memakai morphological closing elips
    (menghilangkan objek gelap biji) diikuti Gaussian blur halus, lalu citra dinormalisasi
    dengan pembagian `gray / background * 220` agar intensitas kertas seragam sebelum Otsu.
    """
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (max(16, w // 8), max(16, h // 8)), interpolation=cv2.INTER_AREA)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, se)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=7)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_CUBIC)
    norm = (gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 220.0
    return np.clip(norm, 0, 255).astype(np.uint8)


def remove_border_components(binary_u8: np.ndarray) -> np.ndarray:
    """Menghapus komponen yang menempel tepat pada tepi bingkai citra (artefak pinggir meja)."""
    labels, n_raw = ndimage.label(binary_u8 > 0, structure=CONNECTIVITY_8)
    if n_raw == 0:
        return binary_u8
    border_mask = np.zeros_like(binary_u8, dtype=bool)
    border_mask[0, :] = border_mask[-1, :] = border_mask[:, 0] = border_mask[:, -1] = True
    border_ids = set(np.unique(labels[border_mask])) - {0}
    if not border_ids:
        return binary_u8
    keep = ~np.isin(labels, list(border_ids))
    return (keep & (binary_u8 > 0)).astype(np.uint8)


def segment_binary(
    gray: np.ndarray,
    fill_holes: bool = True,
    exclude_border: bool = True,
) -> tuple[np.ndarray, int]:
    """Segmentasi citra biner (objek kacang hijau lebih gelap daripada latar kertas putih)."""
    threshold = otsu_numpy(gray)
    binary = gray < threshold
    if fill_holes:
        # Menutup titik pantulan cahaya / hilum putih di tengah biji agar tidak terbelah saat erosi
        binary = ndimage.binary_fill_holes(binary)
    binary_u8 = binary.astype(np.uint8)
    if exclude_border:
        binary_u8 = remove_border_components(binary_u8)
    return binary_u8, threshold


def build_structuring_element(kernel_size: int, kernel_shape: str = "ellipse") -> np.ndarray:
    """Membentuk structuring element untuk erosi morfologi."""
    if kernel_shape == "ellipse":
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    if kernel_shape == "square":
        return np.ones((kernel_size, kernel_size), dtype=np.uint8)
    raise ValueError(f"Bentuk kernel tidak dikenal: {kernel_shape}")


def erode_and_label(
    binary_u8: np.ndarray,
    kernel_size: int = 0,
    iterations: int = 0,
    min_area: int = 120,
    kernel_shape: str = "ellipse",
    return_labels: bool = False,
) -> tuple[np.ndarray | None, int, np.ndarray]:
    """Menjalankan erosi morfologi (opsional) lalu penghitungan objek via scipy.ndimage.label."""
    if kernel_size > 0 and iterations > 0:
        se = build_structuring_element(kernel_size, kernel_shape)
        work = cv2.erode(binary_u8, se, iterations=iterations, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        work = binary_u8

    labels, n_raw = ndimage.label(work, structure=CONNECTIVITY_8)
    if n_raw == 0:
        empty_lbl = labels if return_labels else None
        return empty_lbl, 0, np.array([], dtype=np.int64)

    areas = np.bincount(labels.ravel())[1:]
    valid_mask = areas >= min_area
    valid_areas = areas[valid_mask]
    count = int(valid_areas.size)

    if not return_labels:
        return None, count, valid_areas

    if count == 0:
        return np.zeros_like(labels), 0, np.array([], dtype=np.int64)

    valid_ids = np.where(valid_mask)[0] + 1
    clean_mask = np.isin(labels, valid_ids)
    clean_labels, clean_count = ndimage.label(clean_mask, structure=CONNECTIVITY_8)
    clean_areas = np.bincount(clean_labels.ravel())[1:]
    return clean_labels, int(clean_count), clean_areas


def estimate_count_by_area_detailed(
    areas: np.ndarray,
    ratio_threshold: float = 1.5,
) -> tuple[int, float, int, list[int]]:
    """Kreasi #3 Proposal: estimasi ulang objek menempel sekaligus mengembalikan estimasi per komponen."""
    if areas.size == 0:
        return 0, 0.0, 0, []

    median_area = float(np.median(areas))
    if median_area <= 0.0:
        return int(areas.size), 0.0, 0, [1] * int(areas.size)

    total_estimated = 0
    merged_clusters = 0
    per_comp_counts: list[int] = []
    cutoff = ratio_threshold * median_area

    for area in areas:
        if float(area) > cutoff:
            merged_clusters += 1
            est_k = max(2, int(round(float(area) / median_area)))
            per_comp_counts.append(est_k)
            total_estimated += est_k
        else:
            per_comp_counts.append(1)
            total_estimated += 1

    return int(total_estimated), median_area, int(merged_clusters), per_comp_counts


def estimate_count_by_area(
    areas: np.ndarray,
    ratio_threshold: float = 1.5,
) -> tuple[int, float, int]:
    """Kreasi #3 Proposal: estimasi ulang objek menempel berdasarkan luas > 1.5 x median luas."""
    total_est, med_area, n_merged, _ = estimate_count_by_area_detailed(areas, ratio_threshold=ratio_threshold)
    return total_est, med_area, n_merged
