"""Drops boxes that touch a decoded boundary marker.

The marker posts are part of the course, not landmarks. Known weakness: a real
object right beside a post is dropped with it, and a marker too far away to
decode is not filtered at all.
"""
import cv2
import numpy as np

from config import cfg

_WARNED = False


def _corners_to_bbox(corners, margin):
    c = np.array(corners)
    x1, y1 = c[:, 0].min() - margin, c[:, 1].min() - margin
    x2, y2 = c[:, 0].max() + margin, c[:, 1].max() + margin
    return x1, y1, x2, y2


def _boxes_overlap(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def detect_markers(image_np):
    global _WARNED
    try:
        from aruco_tools import detect_in_image as aruco_detect
    except ImportError:
        if not _WARNED:
            print('[ArUco] WARNING: aruco_tools.py not importable -- marker '
                  'detection DISABLED for this run (the file should ship '
                  'with the package).')
            _WARNED = True
        return []
    try:
        return aruco_detect(cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)) or []
    except Exception as e:
        if not _WARNED:
            print(f'[ArUco] WARNING: detection raised {e!r} -- skipping.')
            _WARNED = True
        return []


def filter_aruco(detections, markers):
    if not detections or not markers:
        return detections
    marker_boxes = [_corners_to_bbox(m['corners'], cfg.aruco_margin_px)
                    for m in markers]

    kept, suppressed = [], 0
    for det in detections:
        if any(_boxes_overlap(det['bbox'], mb) for mb in marker_boxes):
            suppressed += 1
        else:
            kept.append(det)
    if suppressed:
        print(f'[ArUco] {len(markers)} markers, {suppressed} boxes suppressed')
    return kept
