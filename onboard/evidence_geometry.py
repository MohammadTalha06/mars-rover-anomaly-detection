"""Does the outline look man-made? Straight, round, smooth or symmetric.

Helps plain shapes (sphere, cube) that DINOv3 scores low. A low score proves
nothing, because a wrench is as irregular as a rock. So 0.5 means "no opinion"
and the low end is softened.
"""
import cv2
import numpy as np

from config import cfg


def _dominant_contour(gray):
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bin1 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best = None
    for binary in (bin1, cv2.bitwise_not(bin1)):
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                                  np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            frac = area / (h * w)
            if not (0.05 <= frac <= 0.90):
                continue
            if cv2.pointPolygonTest(c, (w / 2, h / 2), False) < 0:
                continue
            if best is None or area > cv2.contourArea(best):
                best = c
    return best


def _straightness(contour):
    peri = cv2.arcLength(contour, True)
    if peri <= 0:
        return 0.5
    approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
    n = len(approx)
    vert_score = float(np.clip((14 - n) / 11.0, 0.0, 1.0))
    peri_ratio = cv2.arcLength(approx, True) / peri
    return float(np.clip(vert_score * np.clip(peri_ratio, 0, 1) ** 2, 0, 1))


def _circularity(contour):
    peri = cv2.arcLength(contour, True)
    area = cv2.contourArea(contour)
    if peri <= 0 or area <= 0:
        return 0.5
    c = 4.0 * np.pi * area / (peri * peri)
    return float(np.clip(c, 0.0, 1.0))


def _convexity(contour):
    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area <= 0:
        return 0.5
    return float(np.clip(area / hull_area, 0.0, 1.0))


def _symmetry(gray):
    edges = cv2.Canny(gray, 40, 120).astype(np.float32) / 255.0
    if edges.sum() < 10:
        return 0.5
    mirrored = cv2.flip(edges, 1)
    edges = cv2.GaussianBlur(edges, (5, 5), 0)
    mirrored = cv2.GaussianBlur(mirrored, (5, 5), 0)
    denom = edges.sum() + mirrored.sum()
    diff = np.abs(edges - mirrored).sum()
    return float(np.clip(1.0 - diff / max(denom, 1e-6), 0.0, 1.0))


def _flatness(gray):
    h, w = gray.shape
    m = gray[int(0.2 * h):int(0.8 * h), int(0.2 * w):int(0.8 * w)]
    if m.size < 64:
        return 0.5
    lap_var = cv2.Laplacian(m, cv2.CV_64F).var()
    return float(np.clip(1.0 - np.log10(max(lap_var, 1.0)) / 3.5, 0.0, 1.0))


def geometry_evidence(image_np, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    H, W = image_np.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if (x2 - x1) < cfg.geometry_min_side or (y2 - y1) < cfg.geometry_min_side:
        return 0.5, {'note': 'crop too small, neutral'}

    crop = image_np[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)

    contour = _dominant_contour(gray)
    if contour is None:
        flat = _flatness(gray)
        sym = _symmetry(gray)
        shading = 0.5 * flat + 0.5 * sym
        sharpen = (cfg.geometry_sharpen_high if shading >= 0.5
                  else cfg.geometry_sharpen_low)
        score = float(np.clip(
            0.5 + cfg.no_contour_confidence * sharpen * (shading - 0.5),
            0.0, 1.0))
        return score, {'contour': False, 'flatness': round(flat, 3),
                       'symmetry': round(sym, 3),
                       'note': 'no contour -- shading-only, damped toward neutral'}

    cues = {
        'straightness': _straightness(contour),
        'circularity': _circularity(contour),
        'convexity': _convexity(contour),
        'symmetry': _symmetry(gray),
        'flatness': _flatness(gray),
    }
    raw = float(np.mean(list(cues.values())))
    sharpen = (cfg.geometry_sharpen_high if raw >= 0.5
              else cfg.geometry_sharpen_low)
    score = float(np.clip(0.5 + sharpen * (raw - 0.5), 0.0, 1.0))
    return score, {k: round(v, 3) for k, v in cues.items()}
