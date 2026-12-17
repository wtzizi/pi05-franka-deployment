"""Independent input-only experiment; reuses locked original model/training helpers."""
import os, sys, json, dataclasses
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'formal_training'))
import runtime as original
import numpy as np
from features import history7


def experiment():
    return Path(os.environ['HISTORY_EXPERIMENT'])


def arm():
    value = os.environ['HISTORY_ARM']
    if value not in ['state10', 'state17']:
        raise ValueError('Unknown arm')
    return value


def input_norm_path():
    return experiment() / 'artifacts' / arm() / 'norm_stats.json'


class Inputs17:

    def __call__(self, d):
        from core import FrankaInputs
        d = dict(d)
        s = np.asarray(d['observation.state'], np.float32)
        if s.shape != (17,):
            raise ValueError('17D physical state required')
        d['observation.state'] = s[:10]
        out = FrankaInputs()(d)
        out['state'] = s.copy()
        return out


class Matched:

    def __init__(self, base, split):
        self.base = base
        self.rows = base.rows
        self.a = base.a
        self.split = split
        identities = json.loads((experiment() / 'artifacts' / (split + '_identities.json')).read_text())
        index = {(eid, t): i for i, (_, eid, t, _) in enumerate(base.ids)}
        self.ids = [tuple(x) for x in identities]
        self.indices = []
        for ep, eid, t, prompt in self.ids:
            i = index[eid, t]
            if tuple(base.ids[i]) != (ep, eid, t, prompt):
                raise ValueError('Matched identity differs')
            history7(self.a[eid], np.array([t]))
            self.indices.append(i)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        d = dict(self.base[self.indices[i]])
        if arm() == 'state17':
            _, eid, t, _ = self.ids[i]
            d['observation.state'] = np.r_[
                np.asarray(d['observation.state'], np.float32),
                history7(self.a[eid], np.array([t]))[0]
            ].astype(np.float32)
        return d


def build(target, split, raw=None):
    if split not in ['train', 'validation']:
        raise ValueError('Test disabled during experiment')
    target = original.setup(target)
    from openpi.training import data_loader as dl
    from openpi.shared import normalize as norm
    from openpi import transforms
    from core import FrankaOutputs
    raw, q, _, data, cfg = original.build(target, split, raw=raw)
    q = Matched(q, split)
    data = dataclasses.replace(data, norm_stats=norm.deserialize_json(input_norm_path().read_text()))
    if arm() == 'state17':
        data = dataclasses.replace(
            data,
            data_transforms=transforms.Group(inputs=[Inputs17()], outputs=[FrankaOutputs()])
        )
    return (raw, q, dl.transform_dataset(q, data), data, cfg)
