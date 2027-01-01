"""Writes what happened in a run to run_log.jsonl, one JSON object per line.

Settings, warnings and per-frame counts go here, so a result can be traced back
to the code that made it. Logging problems never stop a run.
"""
import json
import os
import platform
import sys
from datetime import datetime

from config import cfg


# 'record' is the shape of a detection record, which offboard reads.
# 'package' is this code's own version.
SCHEMA = {
    'record': 'v21',
    'package': 'detection_v23',
}


class RunLog:
    def __init__(self, output_dir=None, name=None, enabled=None):
        self.enabled = cfg.run_log_enabled if enabled is None else enabled
        self.path = None
        self._broken = False
        self._counts = {}
        if not self.enabled:
            return
        out = output_dir or cfg.output_dir
        try:
            os.makedirs(out, exist_ok=True)
            self.path = os.path.join(out, name or cfg.run_log_name)
            open(self.path, 'w').close()
        except Exception as exc:
            print(f'[run_log] DISABLED, could not open log file: {exc}')
            self._broken = True

    def _write(self, obj):
        if not self.enabled or self._broken or not self.path:
            return
        try:
            with open(self.path, 'a') as f:
                f.write(json.dumps(obj, default=str) + '\n')
        except Exception as exc:
            print(f'[run_log] write failed, logging OFF for rest of run: {exc}')
            self._broken = True

    def event(self, kind, **fields):
        self._counts[kind] = self._counts.get(kind, 0) + 1
        self._write({'t': datetime.now().isoformat(), 'kind': kind, **fields})

    def warn(self, where, message, **fields):
        print(f'[{where}] WARNING: {message}')
        self.event('warning', where=where, message=message, **fields)

    def note(self, where, message, **fields):
        print(f'[{where}] {message}')
        self.event('note', where=where, message=message, **fields)

    def header(self, run_name, mode, **extra):
        self.event(
            'run_header',
            run_name=run_name,
            mode=mode,
            package_version=SCHEMA['package'],
            record_schema=SCHEMA['record'],
            python=sys.version.split()[0],
            platform=platform.platform(),
            output_dir=cfg.output_dir,
            config={
                'candidate_thresh': cfg.candidate_thresh,
                'rejection_thresh': cfg.rejection_thresh,
                'live_stride': cfg.live_stride,
                'sky_silhouette_enabled': cfg.sky_silhouette_enabled,
                'sky_silhouette_min_area_frac': cfg.sky_silhouette_min_area_frac,
                'sky_silhouette_max_aspect': cfg.sky_silhouette_max_aspect,
                'sky_silhouette_min_enclosed_sides':
                    cfg.sky_silhouette_min_enclosed_sides,
                'horizon_suppression': cfg.horizon_suppression,
                'object_pos_enabled': cfg.object_pos_enabled,
                'reject_gate_enabled': cfg.reject_gate_enabled,
                'reject_gate_backend': cfg.reject_gate_backend,
                'reject_gate_margin': cfg.reject_gate_margin,
                'save_terrain_bank': cfg.save_terrain_bank,
            },
            **extra)

    def frame(self, frame_name, camera, n_candidates, n_kept, groups=None,
              n_gate_dropped=0, n_pos_ok=0, ms=None):
        self.event('frame', frame=frame_name, camera=camera,
                   n_candidates=n_candidates, n_kept=n_kept,
                   groups=groups or {}, n_gate_dropped=n_gate_dropped,
                   n_pos_ok=n_pos_ok, ms=ms)

    def summary(self, **fields):
        self.event('run_summary', event_counts=dict(self._counts), **fields)
        if self.path:
            print(f'[run_log] wrote {self.path}')
