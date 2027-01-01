"""Plain rectangle maths: overlap, distance, and when two boxes may be merged.
"""
from config import cfg


def boxes_close(a, b, gap):
    x_gap = max(a[0], b[0]) - min(a[2], b[2])
    y_gap = max(a[1], b[1]) - min(a[3], b[3])
    return x_gap <= gap and y_gap <= gap


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def merge_ok(a, b, total_px):
    """Merging should rejoin pieces of one object, not glue two objects together.

    Refuse if the result is too large, or mostly empty space compared with the
    two boxes it came from.
    """
    merged = (min(a[0], b[0]), min(a[1], b[1]),
              max(a[2], b[2]), max(a[3], b[3]))
    if area(merged) / max(total_px, 1) > cfg.max_box_frac:
        return False, merged
    parts = area(a) + area(b)
    if parts > 0 and area(merged) > cfg.merge_max_expansion * parts:
        return False, merged
    return True, merged


def merge_nearby_boxes(boxes, total_px):
    boxes = list(boxes)
    changed = True
    while changed:
        changed = False
        merged_out, used = [], [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            cur = boxes[i]
            used[i] = True
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                if not boxes_close(cur, boxes[j], cfg.merge_gap_px):
                    continue
                ok, cand = merge_ok(cur, boxes[j], total_px)
                if not ok:
                    continue
                cur = cand
                used[j] = True
                changed = True
            merged_out.append(cur)
        boxes = merged_out
    return boxes
