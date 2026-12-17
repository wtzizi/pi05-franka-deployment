"""Wire unmodified, revision-checked OpenPI public loader components to quality wrapper.
This is a DATA loader, not a training entrypoint. No model/checkpoint is instantiated.
"""
import os, subprocess, sys
if sys.version_info < (3, 11):
    raise RuntimeError('Fixed OpenPI requires an independent Python >=3.11 environment')
from pathlib import Path
B = Path(__file__).resolve().parent
os.environ.setdefault('HF_LEROBOT_HOME', str(B / 'output/lerobot'))
os.environ.setdefault('HF_HOME', str(B / 'output/hf_cache'))
os.environ.setdefault('HF_DATASETS_CACHE', str(B / 'output/hf_cache/datasets'))
os.environ.setdefault('OPENPI_DATA_HOME', str(B / 'output/openpi_cache'))
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('WANDB_MODE', 'disabled')
sys.path[:0] = [
    str(B / 'vendor/openpi/src'),
    str(B / 'vendor/openpi/packages/openpi-client/src'),
    str(B / 'vendor/lerobot')
]
from core import REV, LEROBOT_REV


def check_revisions():
    for folder, rev in [('openpi', REV), ('lerobot', LEROBOT_REV)]:
        path = B / 'vendor' / folder
        got = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
        if got != rev:
            raise ValueError('Unapproved upstream revision: ' + folder)
        dirty = subprocess.check_output(
            ['git', '-C', str(path), 'status', '--porcelain', '--untracked-files=no'],
            text=True
        ).strip()
        if dirty:
            raise ValueError('Upstream tracked source modified: ' + folder)
