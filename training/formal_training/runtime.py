"""Formal experiment helpers over the already accepted, unchanged model and loader."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'franka_training'))
import bootstrap
bootstrap.activate()
from loader import setup, build, official_batches, accepted_contract
from core import sha256, physical_action_loss, normalize, unnormalize
import json
import hashlib
import random
import numpy as np
import torch
from scipy.spatial.transform import Rotation


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def seed_for(eid, anchor, seed=9182):
    return int.from_bytes(hashlib.sha256(f'{seed}:{eid}:{anchor}'.encode()).digest()[:4], 'little')


def move(obs, actions):
    import jax
    return (jax.tree.map(lambda x: x.to('cuda'), obs), actions.to('cuda', dtype=torch.float32))


def flow_validation(model, mapped, quality, data, indices, output=None):
    from torch.utils.data import Subset
    was_training = model.training
    model.eval()
    sums = {'all': [0.0, 0]}
    rows = []
    try:
        for idx, (obs, actions) in zip(
            indices,
            official_batches(Subset(mapped, indices), data, 1, len(indices)),
            strict=True
        ):
            _, eid, t, prompt = quality.ids[idx]
            obs, actions = move(obs, actions)
            with torch.random.fork_rng(devices=[0]), torch.no_grad():
                torch.manual_seed(seed_for(eid, t))
                loss = physical_action_loss(model(obs, actions))
            value = float(loss)
            if not np.isfinite(value):
                raise ValueError(f'Nonfinite validation loss {eid}:{t}')
            task = next((r['task'] for r in quality.rows if r['episode_id'] == eid))
            for key in ['all', task, eid]:
                sums.setdefault(key, [0.0, 0])
                sums[key][0] += value
                sums[key][1] += 1
            rows.append({'episode_id': eid, 'anchor': t, 'task': task, 'loss_7d': value})
            if len(rows) % 1000 == 0:
                print(f'Validation progress {len(rows)}/{len(indices)}', flush=True)
        result = {
            'mean_loss_7d': sums['all'][0] / sums['all'][1],
            'windows': len(rows),
            'groups': {k: {'mean': v[0] / v[1], 'count': v[1]} for k, v in sums.items()},
            'seed_rule': 'sha256(9182:episode_id:original_anchor), per-window; no augmentation'
        }
        if output:
            atomic_json(output, {'summary': result, 'rows': rows})
        return result
    finally:
        model.train(was_training)
