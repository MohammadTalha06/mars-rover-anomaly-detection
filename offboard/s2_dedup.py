"""Stage 2: group crops that show the same object.

The rover sees one object dozens of times. Two questions decide whether two
crops belong together: could they be in the same place, and do they look alike?

Groups are compared as a whole (average linkage). The first version joined
crops in chains: if A matched B and B matched C, then A and C were joined even
if they had nothing in common. On a real run that pulled the dish and the
hammer into one group of over 1,300 crops.
"""
import os

import cv2
import numpy as np

from config import cfg
import s0_ingest


def _sharpness(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return 0.0 if img is None else float(cv2.Laplacian(img, cv2.CV_64F).var())


def _rescale(vals):
    v = np.asarray(vals, dtype=np.float64)
    lo, hi = v.min(), v.max()
    return np.full_like(v, 0.5) if hi - lo < 1e-12 else (v - lo) / (hi - lo)


def _xy(d):
    """(x, y) from a pose or position, or (nan, nan)."""
    try:
        return float(d['x']), float(d['y'])
    except (KeyError, TypeError, ValueError):
        return np.nan, np.nan


def _distances(xy):
    d = xy[:, None, :] - xy[None, :, :]
    return np.sqrt((d ** 2).sum(-1))


def match_radius(range_m, truncated):
    """How far apart two positions may be, for every pair of crops."""
    mean_range = 0.5 * (range_m[:, None] + range_m[None, :])
    r = cfg.dedup_object_radius_m + cfg.dedup_object_radius_per_m * mean_range
    return np.where(truncated[:, None] | truncated[None, :],
                    r * cfg.dedup_truncated_radius_mult, r)


def pair_scores(embs, rows):
    """How well each pair fits together. Above 0 speaks for merging.

    Looks: similarity minus the similarity we require.
    Place: if the pair is too far apart, its score can't be above the penalty.
    """
    sim = embs @ embs.T
    obj = [r.get('object_pos') or {} for r in rows]
    obj_xy = np.array([_xy(o) for o in obj])
    rover_xy = np.array([_xy(r.get('pose')) for r in rows])
    range_m = np.array([float(o.get('range_m') or 0) for o in obj])
    truncated = np.array([bool(o.get('truncated')) for o in obj])

    has_obj = ~np.isnan(obj_xy[:, 0])
    both_obj = has_obj[:, None] & has_obj[None, :]
    with np.errstate(invalid='ignore'):      # comparisons with nan are False
        far_obj = _distances(obj_xy) > match_radius(range_m, truncated)
        far_rover = _distances(rover_xy) > cfg.dedup_max_dist_m

    need = np.where(both_obj, cfg.dedup_confirm_threshold, cfg.dedup_threshold)
    far = np.where(both_obj, far_obj, far_rover)
    score = sim - need
    return np.where(far, np.minimum(score, 0) - cfg.dedup_far_penalty,
                    score), sim


def group(score):
    """Merge groups while the average score between their members is above 0."""
    n = len(score)
    if n == 1:
        return [[0]]
    from scipy.cluster.hierarchy import fcluster, linkage
    upper = score[np.triu_indices(n, k=1)]
    top = float(max(upper.max(), 0)) + 1.0
    labels = fcluster(linkage(top - upper, method='average'), t=top,
                      criterion='distance')
    groups = {}
    for i, lab in enumerate(labels):
        groups.setdefault(lab, []).append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def _mean_pose(rows):
    pts = [(*_xy(r['pose']), r['pose'].get('yaw')) for r in rows
           if r.get('pose')]
    pts = [p for p in pts if p[0] == p[0]]
    if not pts:
        return None
    return {'x': round(sum(p[0] for p in pts) / len(pts), 3),
            'y': round(sum(p[1] for p in pts) / len(pts), 3), 'n': len(pts)}


def _mean_object_pos(rows):
    """Average position and how much the sightings disagree about it."""
    pts = np.array([_xy(r['object_pos']) for r in rows if r.get('object_pos')])
    pts = pts[~np.isnan(pts[:, 0])] if len(pts) else pts
    if not len(pts):
        return None
    c = pts.mean(axis=0)
    spread = float(np.sqrt(((pts - c) ** 2).sum(1)).max())
    return {'x': round(float(c[0]), 3), 'y': round(float(c[1]), 3),
            'n': len(pts), 'spread_m': round(spread, 3)}


def _found_by(rows):
    out = {}
    for r in rows:
        g = r.get('group') or 'unknown'
        out[g] = out.get(g, 0) + 1
    return out


def run(run_name):
    rows = s0_ingest.load_manifest(run_name)
    out = s0_ingest.run_dir(run_name)
    embs = np.load(os.path.join(out, 'embeddings.npy'))
    for r in rows:
        r.pop('cluster_id', None)
        r.pop('is_representative', None)

    keep = [i for i, r in enumerate(rows)
            if r['status'] == 'ok' and r.get('reject') is False]
    clusters = []
    if keep:
        score, sim = pair_scores(embs[keep], [rows[i] for i in keep])
        for cid, members in enumerate(group(score)):
            m = [rows[keep[k]] for k in members]
            strength = (
                cfg.pick_w_sharpness
                * _rescale([_sharpness(r['crop_path']) for r in m])
                + cfg.pick_w_confidence
                * _rescale([r.get('onboard_score') or 0.0 for r in m]))
            order = np.argsort(-strength, kind='stable')
            rep = m[order[0]]['crop_id']
            clusters.append({
                'cluster_id': cid,
                'size': len(m),
                'representative': rep,
                'alternates': [m[o]['crop_id'] for o in
                               order[1:1 + cfg.alternates_per_cluster]],
                'members': [r['crop_id'] for r in m],
                'cameras': sorted({r['camera'] for r in m if r['camera']}),
                'min_internal_sim': round(
                    float(sim[np.ix_(members, members)].min()), 4),
                'pose': _mean_pose(m),
                'object_pos': _mean_object_pos(m),
                'groups': _found_by(m),
            })
            for r in m:
                r['cluster_id'] = cid
                r['is_representative'] = r['crop_id'] == rep

    s0_ingest.write_json(clusters, os.path.join(out, 'clusters.json'))
    s0_ingest.save_manifest(rows, run_name)
    n_pos = sum(1 for i in keep if rows[i].get('object_pos'))
    print(f'[dedup] {len(keep)} crops -> {len(clusters)} groups '
          f'(largest {max((c["size"] for c in clusters), default=0)}, '
          f'{sum(c["size"] == 1 for c in clusters)} seen once)')
    print(f'[dedup] {n_pos} of {len(keep)} crops have an object position')
    if keep and n_pos < 0.5 * len(keep):
        print('[dedup] NOTE: most crops have no position, so expect one object '
              'to be split into several groups')
    return clusters
