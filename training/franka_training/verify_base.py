"""Read a converted checkpoint's safetensors HEADER only; used by server startup gate."""
import json
from pathlib import Path
from safetensors import safe_open


def verify_base_header(folder, shape_file):
    folder = Path(folder)
    file = folder / 'model.safetensors'
    expected = json.loads(Path(shape_file).read_text())
    with safe_open(file, framework='pt', device='cpu') as f:
        actual = {k: list(f.get_slice(k).get_shape()) for k in f.keys()}
        metadata = f.metadata() or {}
    # save_model omits a tied tensor and records its relationship in the file metadata.
    missing = set(expected) - set(actual)
    allowed = set()
    for k in missing:
        if metadata.get(k) in actual and expected[k] == actual[metadata[k]]:
            allowed.add(k)
    bad = {k: [expected[k], v] for k, v in actual.items() if k in expected and v != expected[k]}
    if missing - allowed or set(actual) - set(expected) or bad:
        raise ValueError(dict(
            missing=sorted(missing - allowed),
            extra=sorted(set(actual) - set(expected)),
            shapes=bad
        ))
    cfg = json.loads((folder / 'config.json').read_text())
    if cfg.get('action_dim') != 32 or cfg.get('paligemma_variant') != 'gemma_2b' or cfg.get('action_expert_variant') != 'gemma_300m':
        raise ValueError('Converted model config mismatch')
    # H=16 changes action chunk computation, not any parameter shape; H=50 converted weights are reusable.
    return dict(
        status='PASS',
        keys=len(actual),
        shared_keys=sorted(allowed),
        parameter_shapes_checked=True,
        weights_restored=False
    )
