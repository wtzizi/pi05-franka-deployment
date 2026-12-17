"""Version-pinned isolated Transformers overlay; never edit accepted site-packages."""
import sys, os, json, shutil, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).parent


def activate():
    if 'transformers' in sys.modules:
        raise RuntimeError('Activate training overlay before importing transformers')
    import importlib.util, importlib.metadata
    if importlib.metadata.version('transformers') != '4.53.2':
        raise ValueError('Requires locked transformers 4.53.2')
    base = Path(importlib.util.find_spec('transformers').origin).parent
    overlay = HERE / 'transformers_overlay'
    dest = overlay / 'transformers'
    patch = ROOT / 'data_adapter/vendor/openpi/src/openpi/models_pytorch/transformers_replace'
    if not patch.is_dir():
        raise FileNotFoundError(f'Missing OpenPI overlay: {patch}')
    if not dest.exists():
        overlay.mkdir(exist_ok=True)
        shutil.copytree(base, dest, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for p in patch.rglob('*.py'):
            to = dest / p.relative_to(patch)
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, to)
        hashes = {str(p.relative_to(patch)): hashlib.sha256(p.read_bytes()).hexdigest() for p in patch.rglob('*.py')}
        (overlay / 'patch_manifest.json').write_text(json.dumps(hashes, indent=2))
    for rel, sha in json.loads((overlay / 'patch_manifest.json').read_text()).items():
        if hashlib.sha256((dest / rel).read_bytes()).hexdigest() != sha or hashlib.sha256((patch / rel).read_bytes()).hexdigest() != sha:
            raise ValueError('Training overlay changed')
    vendor = ROOT / 'data_adapter/vendor'
    sys.path[:0] = [str(overlay), str(vendor / 'openpi/src'),
                    str(vendor / 'openpi/packages/openpi-client/src'), str(vendor / 'lerobot')]
    sys.path[:0] = [str(ROOT / 'data_adapter'), str(ROOT / 'data_preparation')]
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
    return overlay
