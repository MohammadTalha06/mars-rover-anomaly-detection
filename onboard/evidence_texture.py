"""Texture check: compares the surface in the box with the ground around it.

Compares the amount of fine detail, and which way the edges run.
"""
import cv2
import numpy as np

from config import cfg


def _tex_energy(gray):
    if gray.size < 64:
        return None
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _orient_hist(gray, bins=8):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)
    keep = mag > np.percentile(mag, 60)
    if keep.sum() < 32:
        return None
    hist, _ = np.histogram(ang[keep], bins=bins, range=(0, 1),
                           weights=mag[keep])
    s = hist.sum()
    return hist / s if s > 0 else None


def _chi2(a, b):
    return float(0.5 * np.sum((a - b) ** 2 / (a + b + 1e-9)))


def texture_evidence(image_np, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    H, W = image_np.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    rx = max(6, int(cfg.ring_frac * bw))
    ry = max(6, int(cfg.ring_frac * bh))

    ox1, oy1 = max(0, x1 - rx), max(0, y1 - ry)
    ox2, oy2 = min(W, x2 + rx), min(H, y2 + ry)

    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    inner = gray[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]

    ring_mask = np.zeros((oy2 - oy1, ox2 - ox1), dtype=bool)
    ring_mask[:, :] = True
    iy1, iy2 = y1 - oy1, y2 - oy1
    ix1, ix2 = x1 - ox1, x2 - ox1
    ring_mask[max(0, iy1):max(0, iy2), max(0, ix1):max(0, ix2)] = False
    outer = gray[oy1:oy2, ox1:ox2]
    ring_px = outer[ring_mask]

    if inner.size < 100 or ring_px.size < 200:
        return 0.5, {'note': 'ring unavailable, neutral'}

    e_in = _tex_energy(inner)
    hp = cv2.Laplacian(outer, cv2.CV_64F)
    e_ring = float(hp[ring_mask].var())
    if e_in is None or e_ring <= 0:
        energy_mm = 0.5
    else:
        d = abs(np.log10(max(e_in, 1.0)) - np.log10(max(e_ring, 1.0)))
        energy_mm = float(np.clip(d / cfg.texture_energy_decades, 0.0, 1.0))

    h_in = _orient_hist(inner)
    h_out = _orient_hist(outer)
    if h_in is None or h_out is None:
        orient_mm = 0.5
    else:
        orient_mm = float(np.clip(_chi2(h_in, h_out) / cfg.texture_orient_chi2_scale,
                                  0.0, 1.0))

    score = float(np.clip(cfg.texture_energy_weight * energy_mm
                          + cfg.texture_orient_weight * orient_mm, 0.0, 1.0))
    return score, {'energy_mismatch': round(energy_mm, 3),
                   'orientation_mismatch': round(orient_mm, 3)}
