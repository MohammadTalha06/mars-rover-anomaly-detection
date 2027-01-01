"""Time check: was something flagged in about the same place before.

Keeps a simple list of tracks. Camera views are separate, so each camera gets
its own tracker.
"""
import math

from config import cfg


class _Track:
    __slots__ = ('bbox', 'sightings', 'last_frame')

    def __init__(self, bbox, frame_idx):
        self.bbox = bbox
        self.sightings = 1
        self.last_frame = frame_idx


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1)


def _center_dist(a, b):
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return math.hypot(ax - bx, ay - by)


class TemporalTracker:
    def __init__(self, frame_diag):
        self.tracks = []
        self.frame_idx = 0
        self.frame_diag = frame_diag

    def update(self, detections):
        self.frame_idx += 1
        results = []
        matched_tracks = set()

        for det in detections:
            bbox = det['bbox']
            best, best_key = None, -1.0
            for ti, tr in enumerate(self.tracks):
                if ti in matched_tracks:
                    continue
                iou = _iou(bbox, tr.bbox)
                near = (_center_dist(bbox, tr.bbox)
                        < cfg.temporal_center_frac * self.frame_diag)
                if iou >= cfg.temporal_iou_match or near:
                    key = iou + (0.1 if near else 0.0)
                    if key > best_key:
                        best, best_key = ti, key

            if best is not None:
                tr = self.tracks[best]
                tr.sightings += 1
                tr.bbox = bbox
                tr.last_frame = self.frame_idx
                matched_tracks.add(best)
                age = tr.sightings
            else:
                self.tracks.append(_Track(bbox, self.frame_idx))
                age = 1

            score = 1.0 - math.exp(-(age - 1) / max(cfg.temporal_saturate / 2, 1))
            results.append((min(score, 1.0), age))

        self.tracks = [t for t in self.tracks
                       if self.frame_idx - t.last_frame <= cfg.temporal_max_age]
        return results


def temporal_evidence(tracker, detections):
    if tracker is None:
        return [(0.5, 0)] * len(detections)
    return tracker.update(detections)
