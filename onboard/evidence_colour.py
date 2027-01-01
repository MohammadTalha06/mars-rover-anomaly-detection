"""Is the colour unusual compared with the ground around it?

DINOv3 was trained to ignore colour, so this adds something new. It uses LAB,
because the ground is nearly grey and hue is just noise there. Distance is
measured against the spread of the surrounding pixels (Mahalanobis).
"""
import math

import cv2
import numpy as np

from config import cfg


def _chi2_3_cdf(x):
    if x <= 0.0:
        return 0.0
    return float(math.erf(math.sqrt(x / 2.0))
                 - math.sqrt(2.0 * x / math.pi) * math.exp(-x / 2.0))


def colour_evidence(image_np, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    H, W = image_np.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    rx = max(6, int(cfg.ring_frac * bw))
    ry = max(6, int(cfg.ring_frac * bh))

    ox1, oy1 = max(0, x1 - rx), max(0, y1 - ry)
    ox2, oy2 = min(W, x2 + rx), min(H, y2 + ry)

    lab = cv2.cvtColor(image_np[oy1:oy2, ox1:ox2], cv2.COLOR_RGB2LAB)
    lab = lab.reshape(-1, 3).astype(np.float64)

    ring_mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
    iy1, iy2 = max(0, y1 - oy1), max(0, y2 - oy1)
    ix1, ix2 = max(0, x1 - ox1), max(0, x2 - ox1)
    ring_mask[iy1:iy2, ix1:ix2] = False
    ring_mask = ring_mask.reshape(-1)
    inner_mask = ~ring_mask

    ring_px = lab[ring_mask]
    inner_px = lab[inner_mask]
    if inner_px.shape[0] < 100 or ring_px.shape[0] < 200:
        return 0.5, {'note': 'ring unavailable, neutral'}

    if ring_px.shape[0] > cfg.colour_max_px:
        idx = np.random.default_rng(0).choice(
            ring_px.shape[0], cfg.colour_max_px, replace=False)
        ring_px = ring_px[idx]
    if inner_px.shape[0] > cfg.colour_max_px:
        idx = np.random.default_rng(1).choice(
            inner_px.shape[0], cfg.colour_max_px, replace=False)
        inner_px = inner_px[idx]

    def _mu_k(px):
        mu = px.mean(axis=0)
        d = px - mu
        k = (d.T @ d) / max(px.shape[0] - 1, 1)
        return mu, k + cfg.colour_reg_lambda * np.eye(3)

    mu, K = _mu_k(ring_px)
    Kinv = np.linalg.inv(K)
    d = ring_px - mu
    ring_d2 = np.einsum('ij,jk,ik->i', d, Kinv, d)
    keep = ring_d2 <= np.percentile(ring_d2, 100 - cfg.colour_trim_pct)
    if keep.sum() >= 100:
        mu, K = _mu_k(ring_px[keep])
        Kinv = np.linalg.inv(K)

    d = inner_px - mu
    inner_d2 = np.einsum('ij,jk,ik->i', d, Kinv, d)
    med_d2 = float(np.median(inner_d2))

    score = float(np.clip(_chi2_3_cdf(med_d2), 0.0, 1.0))
    return score, {
        'median_d2': round(med_d2, 2),
        'ring_trimmed_pct': round(100.0 * (1.0 - keep.mean()), 1),
        'mean_ab_dist': round(float(np.linalg.norm(
            inner_px[:, 1:].mean(axis=0) - ring_px[:, 1:].mean(axis=0))), 1),
    }
