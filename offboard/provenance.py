"""Writes how a report was made to provenance.jsonl.

Which code, which settings, which stages, which onboard version, how many calls.
We once had a PDF and couldn't tell which version made it, so now it's logged.
"""
import dataclasses
import json
import os
import platform
import subprocess
import sys
from datetime import datetime

from config import cfg
import s0_ingest

PACKAGE = 'offboard_v6'
READS_SCHEMA = 'v21'


def _git_rev():
    try:
        here = os.path.dirname(os.path.abspath(__file__))

        def git(*args):
            return subprocess.run(['git', *args], cwd=here, text=True,
                                  capture_output=True, timeout=5,
                                  check=True).stdout.strip()
        return git('rev-parse', '--short', 'HEAD') + (
            '-dirty' if git('status', '--porcelain') else '')
    except (OSError, subprocess.SubprocessError):
        return None


def event(run_name, kind, **fields):
    try:
        path = os.path.join(s0_ingest.run_dir(run_name), 'provenance.jsonl')
        with open(path, 'a') as f:
            f.write(json.dumps({'t': datetime.now().isoformat(), 'kind': kind,
                                **fields}, default=str) + '\n')
    except OSError as exc:
        print(f'[provenance] could not write: {exc}')


def run_start(run_name, stages, onboard_dir):
    event(run_name, 'start', stages=stages, onboard_dir=onboard_dir,
          package=PACKAGE, git=_git_rev(), python=sys.version.split()[0],
          platform=platform.platform(), config=dataclasses.asdict(cfg))


def onboard(run_name, rows, header=None):
    """Recorded on every run, also when starting from a later stage."""
    schemas = sorted({str(r.get('record_schema')) for r in rows})
    packages = sorted({str(r.get('package_version')) for r in rows})
    event(run_name, 'onboard', schemas=schemas, packages=packages,
          header=header)
    if schemas not in ([], [READS_SCHEMA]):
        print(f'[provenance] NOTE: onboard records are {schemas}, this code '
              f'expects {READS_SCHEMA}. Older ones have no object position, so '
              f'merging will work less well.')
