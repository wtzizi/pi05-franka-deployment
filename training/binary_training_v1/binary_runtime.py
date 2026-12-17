from pathlib import Path
import os, sys, json, dataclasses, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'history_experiment'))
import hist_runtime as history
from core import sha256


def experiment_binary():
    return Path(os.environ['BINARY_EXPERIMENT'])


def input_norm_path():
    return experiment_binary() / 'artifacts/norm_stats.json'


class BinaryQuality:

    def __init__(self, base, split):
        self.base = base
        self.rows = base.rows
        self.a = base.a
        self.split = split
        self.ids = [tuple(x) for x in json.loads((experiment_binary() / 'artifacts' / (split + '_identities.json')).read_text())]
        ix = {(x[1], x[2]): i for i, x in enumerate(base.ids)}
        self.indices = [ix[x[1], x[2]] for x in self.ids]
        self.labels = {eid: np.load(
            experiment_binary() / 'labels' / (eid + '.npy'),
            allow_pickle=False
        ) for eid in self.a}
        c = json.loads((experiment_binary() / 'artifacts/binary_contract.json').read_text())
        for eid in self.labels:
            if sha256(experiment_binary() / 'labels' / (eid + '.npy')) != c['labels'][eid]:
                raise ValueError('Binary label changed')

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        d = dict(self.base[self.indices[i]])
        _, eid, t, _ = self.ids[i]
        a = np.array(d['action'], copy=True)
        target = self.labels[eid][t + 1:t + 17]
        if len(target) != 16 or not np.isfinite(target).all() or (not np.isin(target, [0, 1]).all()):
            raise ValueError('Unknown binary target')
        a[:, 6] = target
        d['action'] = a
        return d


def build(target, split, raw=None):
    if split not in ['train', 'validation']:
        raise ValueError('Test disabled')
    raw, base, _, data, cfg = history.build(target, split, raw=raw)
    from openpi.training import data_loader as dl
    from openpi.shared import normalize as norm
    q = BinaryQuality(base, split)
    data = dataclasses.replace(data, norm_stats=norm.deserialize_json(input_norm_path().read_text()))
    return (raw, q, dl.transform_dataset(q, data), data, cfg)


def frozen_indices(path, q):
    spec = json.loads(Path(path).read_text())
    out = []
    for r in spec['windows']:
        i = r['quality_index']
        assert (q.ids[i][1], q.ids[i][2]) == (r['episode_id'], r['anchor'])
        out.append(i)
    assert len(set(out)) == len(out) == json.loads((experiment_binary() / 'artifacts/binary_contract.json').read_text())['validation_count']
    return out
