"""Live mode: reads the rover's cameras over ROS 2 and saves what it finds.

Each camera has its own terrain bank and tracker, because each one sees a
different mix of ground, sky and rover. Sharing one bank made the rear camera
report normal ground as an anomaly for the whole run.

Frames are handled one at a time. Running four cameras in parallel threads was
slower, because they all wait for the same GPU.
"""
import json
import math
import os
import time
from collections import defaultdict
from datetime import datetime

import cv2
from PIL import Image

from config import cfg
from evidence_temporal import TemporalTracker
from pipeline import process_frame
from score_calibration import ScoreCalibrator
from terrain_bank import TerrainBank
from visualize import draw_detections
import horizon_model
import io_utils
import object_position
import reject_gate
import run_log


def camera_name(topic):
    """'/cam_front/color/image_raw' -> 'cam_front'"""
    return topic.strip('/').split('/')[0]


def pose_from_odometry(msg):
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                     1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return {'x': round(p.x, 4), 'y': round(p.y, 4), 'yaw': round(yaw, 4)}


class LiveDetector:
    """Everything live mode does apart from ROS itself, so it can be tested."""

    def __init__(self, models, topics, save_every, preview=False):
        self.models = models
        self.save_every = max(1, save_every)
        self.preview = preview
        self.pose = None
        self.odom_count = 0
        self.errors = []
        self.frames = {t: 0 for t in topics}
        self.saved = {t: 0 for t in topics}
        self.ms = defaultdict(list)
        self.trackers = {}
        self.calibrator = ScoreCalibrator()
        self.banks = {t: TerrainBank(models.dino.config.hidden_size,
                                     models.device) for t in topics}
        horizon_model.set_live_mode(True)

        io_utils.ensure_output_dir()
        self.trail = open(os.path.join(cfg.output_dir, 'trail.jsonl'), 'w')
        self.log = run_log.RunLog()
        self.log.header('live', mode='live', topics=list(topics))
        for problem in (object_position.check_geometry()
                        if cfg.object_pos_enabled else []):
            self.log.warn('object_position', problem)
        if cfg.reject_gate_enabled:
            reject_gate.load(device=models.device, log=self.log)

    def on_odometry(self, msg):
        self.pose = pose_from_odometry(msg)
        # The path is logged separately. Detections only happen where there is
        # something to see, so they can't show the whole route.
        if self.odom_count % cfg.trail_every_odom == 0:
            self.trail.write(json.dumps({
                'x': self.pose['x'], 'y': self.pose['y'],
                't': datetime.now().isoformat()}) + '\n')
            self.trail.flush()
        self.odom_count += 1

    def on_frame(self, rgb, topic):
        """Returns False if the user asked to quit from the preview window."""
        n = self.frames[topic]
        self.frames[topic] += 1
        if n % cfg.live_stride != 0:
            return True
        cam = camera_name(topic)
        save = (n // cfg.live_stride) % self.save_every == 0
        name = f"{cam}_{datetime.now().strftime('%H%M%S%f')}"
        if topic not in self.trackers:
            h, w = rgb.shape[:2]
            self.trackers[topic] = TemporalTracker(math.hypot(w, h))
        try:
            t0 = time.perf_counter()
            dets, _, _ = process_frame(
                Image.fromarray(rgb), self.banks[topic], self.models, name,
                cam, save=save, tracker=self.trackers[topic],
                calibrator=self.calibrator, pose=self.pose, log=self.log)
            self.ms[cam].append((time.perf_counter() - t0) * 1000)
            self.saved[topic] += save
        except Exception as exc:
            # One bad frame must not end a long drive.
            self.errors.append((cam, repr(exc)))
            self.log.warn('live', f'{cam}: frame skipped, {exc!r}')
            return True
        return self._show(rgb, dets, cam) if self.preview else True

    def _show(self, rgb, dets, cam):
        cv2.imshow(cam, cv2.cvtColor(draw_detections(rgb, dets),
                                     cv2.COLOR_RGB2BGR))
        return (cv2.waitKey(1) & 0xFF) != ord('q')

    def close(self):
        """Always runs, also after Ctrl-C, which is how live runs normally end."""
        self.trail.close()
        horizon_model.set_live_mode(False)
        if cfg.save_terrain_bank:
            for topic, bank in self.banks.items():
                cam = camera_name(topic)
                try:
                    bank.dump(os.path.join(cfg.output_dir,
                                           f'terrain_bank_{cam}.npz'), cam)
                except Exception as exc:
                    self.log.warn('terrain_bank', f'{cam}: not saved, {exc}')
        for cam, ms in sorted(self.ms.items()):
            print(f'[Live] {cam}: {len(ms)} frames, '
                  f'{sum(ms) / len(ms):.0f} ms each')
        self.log.summary(
            frames_seen={camera_name(t): n for t, n in self.frames.items()},
            frames_saved={camera_name(t): n for t, n in self.saved.items()},
            n_errors=len(self.errors))
        if self.preview:
            cv2.destroyAllWindows()


def run_live(models, args):
    try:
        import rclpy
        from cv_bridge import CvBridge
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Image as RosImage
    except ImportError as exc:
        raise SystemExit(f'[Live] ROS 2 or cv_bridge not found ({exc}).')

    topics = cfg.camera_topics if args.all_cameras else [args.topic]
    print(f'[Live] topics: {topics}')
    print('[Live] Ctrl-C to stop')

    rclpy.init()
    node = rclpy.create_node('mars_anomaly_detector')
    bridge = CvBridge()
    live = LiveDetector(models, topics, args.save_every, args.preview)
    running = {'on': True}

    def on_image(msg, topic):
        bgr = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        running['on'] = live.on_frame(rgb, topic)

    for t in topics:
        node.create_subscription(RosImage, t,
                                 lambda m, tt=t: on_image(m, tt), 10)
    node.create_subscription(Odometry, cfg.odom_topic, live.on_odometry, 20)

    start = time.time()
    try:
        while rclpy.ok() and running['on']:
            if args.duration and time.time() - start >= args.duration:
                break
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        live.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
