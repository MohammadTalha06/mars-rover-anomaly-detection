"""Main way of finding objects: which patches don't look like the ground?

Each frame becomes a 38 x 38 grid of DINOv3 features. Every patch is compared
with the terrain bank, and groups of unfamiliar patches become boxes. There is
no list of target objects anywhere.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T

from config import cfg
from box_utils import merge_nearby_boxes
import box_utils
import horizon_model
import sky_silhouette


_TF = T.Compose([
    T.Resize((cfg.size, cfg.size)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_TRUSTED_CACHE = {}


def extract_patch_features(image_pil, dino, device):
    """One unit-length vector per 16 px patch. The class and register tokens are skipped."""
    px = _TF(image_pil.convert('RGB')).unsqueeze(0).to(device)
    with torch.no_grad():
        out = dino(pixel_values=px)
    skip = 1 + getattr(dino.config, 'num_register_tokens', 0)
    tokens = out.last_hidden_state[0, skip:, :]
    return F.normalize(tokens, dim=1)


def _trusted_patch_indices():
    """Fallback when there is no sky model: top strip and lower middle of the frame."""
    g = cfg.grid
    idx = set()
    c0, c1 = int(0.10 * g), int(0.90 * g)
    for r in range(0, max(1, int(0.15 * g))):
        for c in range(c0, c1):
            idx.add(r * g + c)
    tc0, tc1 = int(0.15 * g), int(0.85 * g)
    for r in range(int(0.65 * g), g):
        for c in range(tc0, tc1):
            idx.add(r * g + c)
    return torch.tensor(sorted(idx), dtype=torch.long)


def _trusted_bool(device):
    if device not in _TRUSTED_CACHE:
        g = cfg.grid
        mask = torch.zeros(g * g, dtype=torch.bool, device=device)
        mask[_trusted_patch_indices().to(device)] = True
        _TRUSTED_CACHE[device] = mask
    return _TRUSTED_CACHE[device]


def scores_to_boxes(score_grid, image_size):
    """Threshold the grid, join nearby patches, and turn each blob into a box."""
    W, H = image_size
    flagged = (score_grid > cfg.candidate_thresh).astype(np.uint8) * 255
    up = cv2.resize(flagged, (W, H), interpolation=cv2.INTER_NEAREST)

    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.dilate_px, cfg.dilate_px))
    up = cv2.dilate(up, dk, iterations=1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    up = cv2.morphologyEx(up, cv2.MORPH_CLOSE, k)
    up = cv2.morphologyEx(up, cv2.MORPH_OPEN, k)

    n, _, stats, _ = cv2.connectedComponentsWithStats(up, connectivity=8)
    boxes, total = [], W * H
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < cfg.min_box_area:
            continue
        if (w * h) / total > cfg.max_box_frac:
            continue
        boxes.append((int(x), int(y), int(x + w), int(y + h)))

    boxes = merge_nearby_boxes(boxes, total)
    boxes = [b for b in boxes
             if ((b[2] - b[0]) * (b[3] - b[1])) / total <= cfg.max_box_frac]

    gh, gw = score_grid.shape
    results = []
    for (x1, y1, x2, y2) in boxes:
        gx1, gx2 = int(x1 / W * gw), max(int(x1 / W * gw) + 1, int(x2 / W * gw))
        gy1, gy2 = int(y1 / H * gh), max(int(y1 / H * gh) + 1, int(y2 / H * gh))
        patch = score_grid[gy1:gy2, gx1:gx2]
        conf = float(patch.mean()) if patch.size else float(score_grid.mean())
        results.append(((x1, y1, x2, y2), conf))
    return results


def _candidate_patch_mask(boxes, image_size):
    g = cfg.grid
    W, H = image_size
    mask = torch.zeros(g * g, dtype=torch.bool)
    for (x1, y1, x2, y2) in boxes:
        gx1 = max(0, int(x1 / W * g) - 1)
        gx2 = min(g, int(np.ceil(x2 / W * g)) + 1)
        gy1 = max(0, int(y1 / H * g) - 1)
        gy2 = min(g, int(np.ceil(y2 / H * g)) + 1)
        for r in range(gy1, gy2):
            mask[r * g + gx1:r * g + gx2] = True
    return mask


def _candidate(bbox, score, group):
    return {
        'bbox': bbox,
        'appearance_raw': round(score, 4),
        'confidence': round(score, 3),
        'label': 'anomaly',
        'group': group,
    }


def detect(image_pil, bank, models, return_heat=False, camera=None,
           sky_frac=None):
    """Propose boxes worth checking. Meant to flag too much, not too little."""
    device = models.device
    feats = extract_patch_features(image_pil, models.dino, device)

    if not bank.frozen:
        trusted = None
        if cfg.trusted_region_mode == 'horizon_model' and sky_frac is not None:
            trusted = horizon_model.trusted_mask(sky_frac)
        if trusted is None:
            trusted = _trusted_bool(device)
        bank.add(feats[trusted.to(device)])

    sil_boxes = sky_silhouette.propose(image_pil, sky_frac, image_pil.size)

    if not bank.ready():
        empty = np.zeros((cfg.grid, cfg.grid), dtype=np.float32)
        dets = [_candidate(b, s, 'sky_silhouette') for b, s in sil_boxes]
        return (dets, empty) if return_heat else dets

    scores = bank.score(feats)
    grid = scores.reshape(cfg.grid, cfg.grid).float().cpu().numpy()
    boxes = scores_to_boxes(grid, image_pil.size)

    # Learn only from patches outside the candidate boxes. Without this, an
    # object that stays in view slowly becomes "normal" and disappears.
    cand_mask = _candidate_patch_mask([b for b, _ in boxes],
                                      image_pil.size).to(device)
    bank.maybe_add(feats[~cand_mask], scores[~cand_mask])

    dets = [_candidate(b, s, 'dino_candidate') for b, s in boxes]
    dino_boxes = [b for b, _ in boxes]
    for bbox, score in sil_boxes:
        if not any(box_utils.iou(bbox, b) > cfg.sky_silhouette_dedup_iou
                   for b in dino_boxes):
            dets.append(_candidate(bbox, score, 'sky_silhouette'))

    return (dets, grid) if return_heat else dets
