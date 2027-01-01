"""Makes and detects ArUco markers.

    python3 aruco_tools.py generate --ids 0 1 2
    python3 aruco_tools.py detect --image photo.jpg
    python3 aruco_tools.py detect --live --all-cameras
"""
import argparse
import os
import sys
import glob
import json
import time
from datetime import datetime

import cv2
import cv2.aruco as aruco
import numpy as np

from config import cfg

ARUCO_DICT_NAME = 'DICT_4X4_50'
MARKER_IDS      = list(range(9))
MARKER_SIZE_PX  = 200
BORDER_BITS     = 1
OUTPUT_DIR      = 'aruco_output'

# Side length in metres. Not measured, so treat marker distances as rough.
MARKER_REAL_M   = 0.15

DEFAULT_DIST = np.zeros((5, 1), dtype=np.float64)


def default_camera_matrix(image_shape):
    """Ideal pinhole camera for this image size and the rover's field of view."""
    h, w = image_shape[:2]
    f = (w / 2) / np.tan(np.radians(cfg.camera_hfov_deg) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)


def get_aruco_dict():
    return aruco.getPredefinedDictionary(getattr(aruco, ARUCO_DICT_NAME))


def get_detector_params():
    params = aruco.DetectorParameters()
    params.minMarkerPerimeterRate  = 0.02
    params.maxMarkerPerimeterRate  = 4.0
    params.polygonalApproxAccuracyRate = 0.05
    return params


_DETECTOR = None


def _get_detector():
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = aruco.ArucoDetector(get_aruco_dict(), get_detector_params())
    return _DETECTOR


def generate_markers(ids, size_px, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    adict = get_aruco_dict()
    paths = []

    for mid in ids:
        img = np.zeros((size_px, size_px), dtype=np.uint8)
        marker_img = aruco.generateImageMarker(adict, mid, size_px, img, BORDER_BITS)
        path = os.path.join(output_dir, f'marker_{mid:02d}.png')
        cv2.imwrite(path, marker_img)
        paths.append(path)
        print(f'  [Gen] ID {mid:2d} → {path}')

    _make_print_sheet(ids, size_px, output_dir)
    return paths


def _make_print_sheet(ids, size_px, output_dir):
    cols  = 3
    rows  = (len(ids) + cols - 1) // cols
    pad   = 20
    label = 30
    cell  = size_px + 2 * pad
    sheet_w = cols * cell
    sheet_h = rows * (cell + label) + pad

    sheet = np.ones((sheet_h, sheet_w), dtype=np.uint8) * 255
    adict = get_aruco_dict()

    for i, mid in enumerate(ids):
        col = i % cols
        row = i // cols
        x = col * cell + pad
        y = row * (cell + label) + pad

        marker_img = aruco.generateImageMarker(adict, mid, size_px)
        sheet[y:y+size_px, x:x+size_px] = marker_img

        lbl = f'ID {mid}  [{ARUCO_DICT_NAME}]'
        cv2.putText(sheet, lbl, (x, y + size_px + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1)

    sheet_path = os.path.join(output_dir, 'markers_print_sheet.png')
    cv2.imwrite(sheet_path, sheet)
    print(f'  [Gen] Print sheet → {sheet_path}')


def detect_in_image(image_np, camera_matrix=None, dist_coeffs=None):
    detector = _get_detector()

    gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY) \
        if len(image_np.shape) == 3 else image_np
    corners, ids, rejected = detector.detectMarkers(gray)

    results = []
    if ids is None:
        return results

    K    = (camera_matrix if camera_matrix is not None
            else default_camera_matrix(image_np.shape))
    dist = dist_coeffs   if dist_coeffs   is not None else DEFAULT_DIST

    for i, mid in enumerate(ids.flatten()):
        c = corners[i][0]
        cx = float(c[:, 0].mean())
        cy = float(c[:, 1].mean())

        half = MARKER_REAL_M / 2.0
        obj_pts = np.array([
            [-half,  half, 0], [half,  half, 0],
            [ half, -half, 0], [-half, -half, 0],
        ], dtype=np.float64)
        img_pts = c.astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)

        pose = None
        if ok:
            tvec = tvec.flatten()
            rvec = rvec.flatten()
            pose = {
                'rvec':       rvec.tolist(),
                'tvec':       tvec.tolist(),
                'distance_m': round(float(np.linalg.norm(tvec)), 3),
            }
        else:
            print(f'[ArUco] WARNING: ID {int(mid)} decoded but solvePnP '
                  f'pose failed -- marker kept for suppression, distance '
                  f'unavailable.')

        results.append({
            'id':      int(mid),
            'corners': c.tolist(),
            'centre':  [round(cx, 1), round(cy, 1)],
            'pose':    pose,
        })

    return results


def draw_detections(image_np, results, camera_matrix=None, dist_coeffs=None):
    vis = image_np.copy()
    K    = (camera_matrix if camera_matrix is not None
            else default_camera_matrix(image_np.shape))
    dist = dist_coeffs   if dist_coeffs   is not None else DEFAULT_DIST

    for r in results:
        corners = np.array(r['corners'], dtype=np.float32).reshape(1, 4, 2)
        aruco.drawDetectedMarkers(vis, [corners])

        cx, cy = int(r['centre'][0]), int(r['centre'][1])
        p = r['pose']
        if p is not None:
            rvec = np.array(p['rvec'], dtype=np.float64)
            tvec = np.array(p['tvec'], dtype=np.float64)
            cv2.drawFrameAxes(vis, K, dist, rvec, tvec, MARKER_REAL_M * 0.5)
            lbl = f"ID {r['id']}  {p['distance_m']:.2f}m"
        else:
            lbl = f"ID {r['id']}  (no pose)"
        cv2.putText(vis, lbl, (cx - 30, cy - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    return vis


def run_generate(args):
    ids = args.ids if args.ids else MARKER_IDS
    print(f'\n[Generate] Dict: {ARUCO_DICT_NAME}  IDs: {ids}  Size: {args.size}px')
    generate_markers(ids, args.size, args.output)
    print(f'[Generate] Done → {args.output}/')


def run_detect_image(args):
    os.makedirs(args.output, exist_ok=True)
    img = cv2.imread(args.image)
    if img is None:
        print(f'[Error] Cannot read {args.image}')
        return

    results = detect_in_image(img)
    print(f'\n[Detect] {args.image}  →  {len(results)} markers found')
    for r in results:
        p = r['pose']
        if p is not None:
            print(f"  ID {r['id']:2d}  centre={r['centre']}  "
                  f"dist={p['distance_m']}m  "
                  f"tvec=[{p['tvec'][0]:.3f}, {p['tvec'][1]:.3f}, {p['tvec'][2]:.3f}]")
        else:
            print(f"  ID {r['id']:2d}  centre={r['centre']}  dist=n/a (pose failed)")

    vis = draw_detections(img, results)
    name = os.path.splitext(os.path.basename(args.image))[0]
    vis_path = os.path.join(args.output, f'{name}_aruco.jpg')
    cv2.imwrite(vis_path, vis)
    print(f'[Output] {vis_path}')

    json_path = os.path.join(args.output, f'{name}_aruco.json')
    payload = {'image': args.image, 'timestamp': datetime.now().isoformat(), 'markers': results}
    with open(json_path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'[Output] {json_path}')

    if not args.no_vis:
        cv2.imshow('ArUco Detection', vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_detect_folder(args):
    os.makedirs(args.output, exist_ok=True)
    exts = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']
    paths = []
    for ext in exts:
        paths += glob.glob(os.path.join(args.folder, ext))
    paths = sorted(paths)

    if not paths:
        print(f'[Error] No images in {args.folder}')
        return

    all_results = []
    for idx, path in enumerate(paths):
        img = cv2.imread(path)
        if img is None:
            continue
        results = detect_in_image(img)
        name = os.path.splitext(os.path.basename(path))[0]
        print(f'[{idx+1}/{len(paths)}] {path}  →  {len(results)} markers')
        for r in results:
            p = r['pose']
            if p is not None:
                print(f"  ID {r['id']:2d}  dist={p['distance_m']}m")
            else:
                print(f"  ID {r['id']:2d}  dist=n/a (pose failed)")

        vis = draw_detections(img, results)
        cv2.imwrite(os.path.join(args.output, f'{name}_aruco.jpg'), vis)
        all_results.append({'image': path, 'markers': results})

    json_path = os.path.join(args.output, 'aruco_all.json')
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f'\n[Output] {json_path}')


def run_detect_live(args):
    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import Image as RosImage
        from cv_bridge import CvBridge
    except ImportError:
        print('[Error] ROS2 / cv_bridge not found.')
        sys.exit(1)

    os.makedirs(args.output, exist_ok=True)
    topics = cfg.camera_topics if args.all_cameras else [args.topic]
    print(f'\n[Live] Topics: {topics}')
    print('[Live] Press Q to quit, S to snapshot')

    class ArucoNode(Node):
        def __init__(self):
            super().__init__('criss_aruco')
            self.bridge    = CvBridge()
            self.last_dets = {t: [] for t in topics}
            for topic in topics:
                self.create_subscription(
                    RosImage, topic,
                    lambda msg, t=topic: self.on_image(msg, t), 10
                )

        def on_image(self, msg, topic):
            try:
                frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                results = detect_in_image(frame)
            except Exception as e:
                self.get_logger().warn(f'[{topic}] frame skipped: {e!r}')
                return
            self.last_dets[topic] = results

            vis = draw_detections(frame, results)
            cv2.putText(vis,
                f'{topic.split("/")[1]}  {len(results)} markers',
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow(f'ArUco — {topic.split("/")[1]}', vis)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                rclpy.shutdown()
            elif key == ord('s'):
                ts   = datetime.now().strftime('%H%M%S')
                name = f'{topic.split("/")[1]}_{ts}'
                cv2.imwrite(os.path.join(args.output, f'{name}.jpg'), vis)
                payload = {'topic': topic, 'timestamp': datetime.now().isoformat(),
                           'markers': results}
                with open(os.path.join(args.output, f'{name}.json'), 'w') as f:
                    json.dump(payload, f, indent=2)
                self.get_logger().info(f'[Snapshot] {len(results)} markers → {name}')

    rclpy.init()
    node = ArucoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description='CRISS ArUco Marker Tools')
    sub = parser.add_subparsers(dest='cmd', required=True)

    gen = sub.add_parser('generate', help='Generate marker images')
    gen.add_argument('--ids',    type=int, nargs='+', help='Marker IDs (default: 0-8)')
    gen.add_argument('--size',   type=int, default=MARKER_SIZE_PX, help='Pixels per side')
    gen.add_argument('--output', default=OUTPUT_DIR)

    det = sub.add_parser('detect', help='Detect markers in image/folder/live')
    mode = det.add_mutually_exclusive_group(required=True)
    mode.add_argument('--image',  help='Single image')
    mode.add_argument('--folder', help='Folder of images')
    mode.add_argument('--live',   action='store_true')
    det.add_argument('--topic',       default=cfg.default_topic)
    det.add_argument('--all-cameras', action='store_true')
    det.add_argument('--output',      default=OUTPUT_DIR)
    det.add_argument('--no-vis',      action='store_true')

    args = parser.parse_args()

    if args.cmd == 'generate':
        run_generate(args)
    elif args.cmd == 'detect':
        if args.image:
            run_detect_image(args)
        elif args.folder:
            run_detect_folder(args)
        elif args.live:
            run_detect_live(args)


if __name__ == '__main__':
    main()
