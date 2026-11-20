"""Q4 - From anomaly map to defect zones (mask, red contours, % of surface)."""
import cv2
import numpy as np


def clean_mask(mask: np.ndarray, kernel_size: int = 5, min_area: int = 100) -> np.ndarray:
    """Morphological OPEN (removes specks) then CLOSE (fills holes), then drop
    connected components smaller than min_area pixels."""
    m = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


def defect_mask(amap: np.ndarray, pixel_threshold: float, **clean_kwargs) -> np.ndarray:
    return clean_mask(amap > pixel_threshold, **clean_kwargs)


def pixel_threshold_from_val(val_maps: np.ndarray, max_zone_ratio: float = 0.05,
                             min_area: int = 100) -> float:
    """Lowest pixel threshold such that at most `max_zone_ratio` of the NORMAL
    validation images still show a red zone after cleaning.

    Same spirit as the image threshold (95th percentile -> ~5 % of normal parts
    flagged): here, at most ~5 % of normal parts get a (false) red zone.
    Uses validation images only, never the test set.
    """
    max_images = int(np.floor(max_zone_ratio * len(val_maps)))
    candidates = np.percentile(val_maps, np.linspace(99.0, 100.0, 101))  # step 0.01
    for thr in candidates:  # ascending -> first one that passes is the lowest
        n_with_zone = sum(defect_mask(m, thr, min_area=min_area).any() for m in val_maps)
        if n_with_zone <= max_images:
            return float(thr)
    return float(candidates[-1])


def find_contours(mask: np.ndarray) -> list:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


def draw_contours(image_bgr: np.ndarray, contours: list, mask_size: int,
                  thickness: int = 3) -> np.ndarray:
    """Draw contours found on a mask_size x mask_size mask onto the ORIGINAL
    image (any size) in red. Coordinates are rescaled."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    sx, sy = w / mask_size, h / mask_size
    scaled = [(c.astype(np.float32) * [sx, sy]).astype(np.int32) for c in contours]
    cv2.drawContours(out, scaled, -1, (0, 0, 255), thickness)
    return out


def object_mask_from_mean(mean_img: np.ndarray) -> np.ndarray:
    """Mask of the part from the mean normal image. For `bottle` the part is
    DARKER than the white background -> Otsu threshold, inverted, then keep the
    largest component and fill it."""
    gray = (mean_img.mean(axis=2) * 255).astype(np.uint8)
    _, m = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled, [biggest], -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)

def defect_percentage(mask: np.ndarray, object_mask: np.ndarray | None = None) -> float:
    if object_mask is None or object_mask.sum() == 0:
        return float(mask.mean() * 100)
    return float((mask & object_mask).sum() / object_mask.sum() * 100)


def heatmap_overlay(image_bgr: np.ndarray, amap: np.ndarray, vmax: float,
                    alpha: float = 0.5) -> np.ndarray:
    """Colour anomaly map (JET) blended on the image, resized to the image."""
    h, w = image_bgr.shape[:2]
    a = np.clip(amap / max(vmax, 1e-6), 0, 1)
    a = cv2.resize((a * 255).astype(np.uint8), (w, h))
    heat = cv2.applyColorMap(a, cv2.COLORMAP_JET)
    return cv2.addWeighted(image_bgr, 1 - alpha, heat, alpha, 0)
