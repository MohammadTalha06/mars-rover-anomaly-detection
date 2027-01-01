"""Turns a raw score into "how high is this compared with recent ones?".

Some checks give nearly everything a high score, which makes them useless in an
average. Ranking against the last 200 scores puts them on the same footing.
"""
from collections import deque

from config import cfg


class ScoreCalibrator:

    def __init__(self):
        self._windows = {}

    def calibrate(self, module_name, raw_score):
        if raw_score is None:
            return None
        window = self._windows.setdefault(
            module_name, deque(maxlen=cfg.calib_window))

        if len(window) < cfg.calib_min_samples:
            calibrated = raw_score
        else:
            less = sum(1 for v in window if v < raw_score)
            equal = sum(1 for v in window if v == raw_score)
            calibrated = (less + 0.5 * equal) / len(window)

        window.append(raw_score)
        return calibrated

    def status(self):
        return {k: len(v) for k, v in self._windows.items()}
