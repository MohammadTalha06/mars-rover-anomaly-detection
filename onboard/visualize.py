"""Draws detections on a frame.
"""
import cv2

BOX_COLOR = (0, 255, 120)
TEXT_COLOR = (0, 255, 120)


def draw_detections(image_np, detections):
    vis = image_np.copy()
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det['bbox']
        cv2.rectangle(vis, (x1, y1), (x2, y2), BOX_COLOR, 2)
        label = f"#{i+1} {det['label']} {det['confidence']:.2f}"
        sky = det.get('sky_overlap')
        if sky is not None:
            label += f' [sky {sky:.2f}]'
        cv2.putText(vis, label, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
    return vis
