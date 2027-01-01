"""Context check: is it a single thing with calm ground around it.

Looks at the anomaly grid: a small hot spot in quiet terrain scores high, part
of a large messy area scores low. This is what kept the wrench.
"""
import numpy as np

from config import cfg


def _box_to_grid(bbox, image_size, grid_shape):
    W, H = image_size
    gh, gw = grid_shape
    x1, y1, x2, y2 = bbox
    gx1 = int(np.clip(x1 / W * gw, 0, gw - 1))
    gx2 = int(np.clip(np.ceil(x2 / W * gw), gx1 + 1, gw))
    gy1 = int(np.clip(y1 / H * gh, 0, gh - 1))
    gy2 = int(np.clip(np.ceil(y2 / H * gh), gy1 + 1, gh))
    return gx1, gy1, gx2, gy2


def context_evidence(score_grid, bbox, image_size):
    gh, gw = score_grid.shape
    gx1, gy1, gx2, gy2 = _box_to_grid(bbox, image_size, (gh, gw))

    r = 2
    ox1, oy1 = max(0, gx1 - r), max(0, gy1 - r)
    ox2, oy2 = min(gw, gx2 + r), min(gh, gy2 + r)

    ring_mask = np.zeros((oy2 - oy1, ox2 - ox1), dtype=bool)
    ring_mask[:, :] = True
    ring_mask[gy1 - oy1:gy2 - oy1, gx1 - ox1:gx2 - ox1] = False
    ring_vals = score_grid[oy1:oy2, ox1:ox2][ring_mask]

    if ring_vals.size < 4:
        return 0.5, {'note': 'ring unavailable, neutral'}

    isolation = float((ring_vals < cfg.candidate_thresh).mean())

    inner = score_grid[gy1:gy2, gx1:gx2]
    inner_mass = float(np.clip(inner - cfg.candidate_thresh, 0, None).sum())
    ring_mass = float(np.clip(ring_vals - cfg.candidate_thresh, 0, None).sum())
    compactness = (inner_mass / (inner_mass + ring_mass)
                   if (inner_mass + ring_mass) > 1e-9 else 0.5)

    score = float(np.clip(cfg.context_isolation_weight * isolation
                          + cfg.context_compactness_weight * compactness, 0.0, 1.0))
    return score, {'isolation': round(isolation, 3),
                   'compactness': round(compactness, 3)}
