"""Portable official OpenPI pipeline, filtered by immutable global episode/row IDs."""
import os, sys, json, csv
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data_adapter'))
from core import (H, FPS, FrankaInputs, FrankaOutputs, PhysicalFloat32, load_arrays, sha256, valid_anchors)


def setup(target):
    target = Path(target).resolve()
    # Must run before importing LeRobot/HuggingFace: their constants are captured at import.
    for key, value in {
        'HF_LEROBOT_HOME': target / 'lerobot',
        'HF_HOME': target / 'hf_cache',
        'HF_DATASETS_CACHE': target / 'hf_cache/datasets',
        'OPENPI_DATA_HOME': ROOT / 'data_adapter/output/openpi_cache'
    }.items():
        os.environ[key] = str(value)
    import official_interface
    official_interface.check_revisions()
    return target


class Windows:

    def __init__(self, raw, target, split):
        self.raw = raw
        self.target = Path(target)
        self.split = split
        self.rows = list(csv.DictReader((self.target / 'split_manifest.csv').open()))
        self.a = {}
        self.ids = []
        self.offset = {}
        offset = 0
        for row in self.rows:
            eid = row['episode_id']
            self.offset[eid] = offset
            offset += int(row['rows'])
            if row['split'] != split:
                continue
            a = load_arrays(self.target / 'lerobot/franka/full68/sidecars' / eid)
            self.a[eid] = a
            anchors = valid_anchors(a)
            if len(anchors) != int(row['valid_windows']):
                raise ValueError('Window count mismatch')
            self.ids.extend(((
                int(row['dataset_episode_index']),
                eid,
                int(t),
                row['task_instruction']
            ) for t in anchors))
        if len(raw) != offset:
            raise ValueError('Global row count mismatch')
        if not self.ids:
            raise ValueError('Empty split')
        with (self.target / 'valid_windows.csv').open() as f:
            declared = [(
                int(r['dataset_episode_index']),
                r['episode_id'],
                int(r['anchor_grid']),
                int(r['action_stop_exclusive'])
            ) for r in csv.DictReader(f) if r['split'] == split]
        actual = [(ep, eid, t, t + H) for ep, eid, t, _ in self.ids]
        if declared != actual:
            raise ValueError('Frozen valid-window index differs from sidecar masks')

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        ep, eid, t, prompt = self.ids[i]
        a = self.a[eid]
        d = self.raw[self.offset[eid] + t]
        if int(d['episode_index']) != ep or int(d['frame_index']) != t:
            raise ValueError('Global identity mismatch')
        if not np.isclose(float(d['timestamp']), t / FPS, atol=2e-05, rtol=0):
            raise ValueError('Timestamp mismatch')
        if np.asarray(d.get('action_is_pad', False)).any():
            raise ValueError('Temporal padding forbidden')
        if not np.allclose(np.asarray(d['action']), a['action'][t:t + H], atol=1e-09, rtol=1e-06):
            raise ValueError('Action window mismatch')
        if str(d['prompt']) != prompt:
            raise ValueError('Wrong task prompt')
        if not np.allclose(
            np.asarray(d['observation.state']),
            a['observation_state'][t],
            atol=0,
            rtol=0
        ):
            raise ValueError('State mismatch')
        return d


def build(target, split, raw=None):
    target = setup(target)
    from openpi.training import config, data_loader as dl
    from openpi.models.pi0_config import Pi0Config
    from openpi.shared import normalize as norm
    from openpi import transforms
    model = Pi0Config(
        pi05=True,
        action_horizon=H,
        action_dim=32,
        discrete_state_input=True,
        pytorch_compile_mode=None
    )
    data = config.DataConfig(
        repo_id='franka/full68',
        action_sequence_keys=('action',),
        prompt_from_task=True,
        use_quantile_norm=True,
        norm_stats=norm.load(target),
        data_transforms=transforms.Group(inputs=[FrankaInputs()], outputs=[FrankaOutputs()]),
        model_transforms=transforms.Group(inputs=[
            PhysicalFloat32(),
            *config.ModelTransformFactory()(model).inputs
        ])
    )
    if raw is None:
        raw = dl.create_torch_dataset(data, H, model)
    quality = Windows(raw, target, split)
    mapped = dl.transform_dataset(quality, data)
    return (raw, quality, mapped, data, model)


def official_batches(mapped, data, batch_size=2, num_batches=1, sampler=None):
    from openpi.training import data_loader as dl
    return dl.DataLoaderImpl(
        data,
        dl.TorchDataLoader(
            mapped,
            local_batch_size=batch_size,
            sharding=None,
            shuffle=False,
            sampler=sampler,
            num_batches=num_batches,
            num_workers=0,
            framework='pytorch'
        )
    )


def accepted_contract(target):
    """Reject changed split/norm/window files after acceptance, including after server transfer."""
    target = Path(target)
    path = target / 'acceptance.json'
    if not path.exists():
        raise ValueError('Dataset acceptance report is missing')
    accepted = json.loads(path.read_text())
    if accepted.get('status') != 'PASS' or len(accepted.get('episodes', [])) != 68:
        raise ValueError('Require accepted full68 dataset')
    for name, key in [
        ('split_manifest.csv', 'split_sha256'),
        ('norm_stats.json', 'norm_sha256'),
        ('valid_windows.csv', 'windows_sha256')
    ]:
        if key not in accepted or sha256(target / name) != accepted[key]:
            raise ValueError('Accepted dataset asset changed or is not frozen: ' + name)
    return accepted
