"""Second way of finding objects: anything that sticks up into the sky.

DINOv3 compares texture, and a dark shape against a bright sky has almost none.
It missed the hammer, wrench and dish for that reason. This check needs no
memory, so it also works from the first frame.

It fires a lot, because ridges stick up too. The three limits at the bottom of
config.py can tighten it, but they are off: in testing, this was the only thing
that found the hammer.
"""
import cv2
import numpy as np

from config import cfg


def propose(image_pil, sky_frac, image_size):
    if not cfg.sky_silhouette_enabled or sky_frac is None:
        return []

    try:
        confident_sky = (sky_frac >= cfg.horizon_sky_confidence
                        ).cpu().numpy().astype(np.uint8)
    except Exception:
        return []

    if confident_sky.mean() < cfg.sky_silhouette_min_sky_frac:
        return []

    g = confident_sky.shape[0]
    W, H = image_size

    k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (cfg.sky_silhouette_dilate_patches,) * 2)
    sky_region = cv2.dilate(confident_sky, k, iterations=1)

    silhouette = ((sky_region > 0) & (confident_sky == 0)).astype(np.uint8)
    if silhouette.sum() < 1:
        return []

    up = cv2.resize(silhouette * 255, (W, H), interpolation=cv2.INTER_NEAREST)
    n, _, stats, _ = cv2.connectedComponentsWithStats(up, connectivity=8)

    candidates = []
    for i in range(1, n):
        x, y, w, h, area_px = stats[i]
        if area_px < cfg.min_box_area:
            continue
        bbox = (int(x), int(y), int(x + w), int(y + h))
        if (w * h) / (W * H) > cfg.max_box_frac:
            continue

        if cfg.sky_silhouette_min_area_frac > 0.0:
            if area_px / float(W * H) < cfg.sky_silhouette_min_area_frac:
                continue
        if cfg.sky_silhouette_max_aspect > 0.0:
            long_side, short_side = max(w, h), max(min(w, h), 1)
            if long_side / short_side > cfg.sky_silhouette_max_aspect:
                continue
        if cfg.sky_silhouette_min_enclosed_sides > 0:
            gx1 = max(0, int(x / W * g))
            gx2 = min(g, int(np.ceil((x + w) / W * g)))
            gy1 = max(0, int(y / H * g))
            gy2 = min(g, int(np.ceil((y + h) / H * g)))
            sides = 0
            if gy1 - 1 >= 0 and confident_sky[gy1 - 1, gx1:gx2].any():
                sides += 1
            if gx1 - 1 >= 0 and confident_sky[gy1:gy2, gx1 - 1].any():
                sides += 1
            if gx2 < g and confident_sky[gy1:gy2, gx2].any():
                sides += 1
            if sides < cfg.sky_silhouette_min_enclosed_sides:
                continue

        candidates.append((bbox, cfg.sky_silhouette_appearance_raw))

    return candidates
