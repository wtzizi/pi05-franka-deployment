"""Franka 24Hz data contract. No model training or modification of source data."""
import hashlib, json
from pathlib import Path
import numpy as np
REV = '215abfb217dbac7d5f1273282331b9b1866c0479'
LEROBOT_REV = '0cf864870cf29f4738d3ade893e6fd13fbd7cdb5'
H = 16
FPS = 24
STATE_DIM = 10
ACTION_DIM = 7
MODEL_DIM = 32
CAMERA_KEYS = ('observation.images.external', 'observation.images.wrist')


def load_arrays(folder):
    with np.load(Path(folder) / 'aligned.npz', allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def valid_anchors(a, h=H):
    """All h original transitions must be valid, and all h+1 endpoint observations."""
    n = len(a['grid_time_s'])
    assert h > 0
    if a['action'].shape != (n, 7) or a['observation_state'].shape != (n, 10):
        raise ValueError('Physical dimensions mismatch')
    if not np.allclose(np.diff(a['grid_time_s']), 1 / FPS, rtol=0, atol=3e-07):
        raise ValueError('Nonuniform grid')
    obs = a['numeric_valid'] & a['image_valid'].all(axis=1) & np.isfinite(a['observation_state']).all(axis=1)
    act = a['action_valid'] & np.isfinite(a['action']).all(axis=1)
    bad_o = np.r_[0, np.cumsum(~obs)]
    bad_a = np.r_[0, np.cumsum(~act)]
    t = np.arange(max(n - h, 0), dtype=np.int64)
    return t[(bad_o[t + h + 1] == bad_o[t]) & (bad_a[t + h] == bad_a[t])]


def compute_norm(episodes, split_map):
    """Only training-window coverage, each physical row counted once despite overlap.
 State population = eligible current observation anchors; action population = union of target rows.
 """
    states = []
    actions = []
    provenance = []
    for eid, a in episodes.items():
        if eid not in split_map:
            raise ValueError('Episode missing from split manifest: ' + eid)
        if split_map[eid] != 'train':
            continue
        anchors = valid_anchors(a)
        if not len(anchors):
            continue
        covered = np.unique((anchors[:, None] + np.arange(H)).reshape(-1))
        states.append(a['observation_state'][anchors].astype(np.float64))
        actions.append(a['action'][covered].astype(np.float64))
        provenance.append(dict(
            episode_id=eid,
            split='train',
            state_rows=anchors.tolist(),
            action_rows=covered.tolist()
        ))
    if not states:
        raise ValueError('No valid training-window observations; never fall back to validation/test')
    result = {}
    for key, parts in [('state', states), ('actions', actions)]:
        x = np.concatenate(parts)
        assert np.isfinite(x).all()
        result[key] = {
            k: v.tolist() for k,
            v in dict(
                mean=x.mean(0),
                std=x.std(0),
                q01=np.quantile(x, 0.01, axis=0),
                q99=np.quantile(x, 0.99, axis=0)
            ).items()
        }
    return (result, provenance)


def normalize(x, stats):
    q01 = np.asarray(stats['q01'])
    q99 = np.asarray(stats['q99'])
    return ((x - q01) / (q99 - q01 + 1e-06) * 2 - 1).astype(np.float32)


def unnormalize(x, stats):
    return (x + 1) / 2 * (np.asarray(stats['q99']) - np.asarray(stats['q01']) + 1e-06) + np.asarray(stats['q01'])


def pad32(x, physical_dim):
    x = np.asarray(x, dtype=np.float32)
    if x.shape[-1] != physical_dim or not np.isfinite(x).all():
        raise ValueError('Invalid physical tensor')
    return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, MODEL_DIM - physical_dim)])


def rgb_hwc(image):
    """Input contract is RGB uint8 HWC or LeRobot RGB float CHW in [0,1]."""
    if hasattr(image, 'detach'):
        image = image.detach().cpu().numpy()
    x = np.asarray(image)
    if x.ndim != 3:
        raise ValueError('Invalid image dimensions')
    if x.shape[0] == 3 and x.shape[-1] != 3:
        x = x.transpose(1, 2, 0)
    if x.shape[-1] != 3:
        raise ValueError('RGB channels required')
    if np.issubdtype(x.dtype, np.floating):
        if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError('Expected image in [0,1]')
        x = np.rint(x * 255).astype(np.uint8)
    if x.dtype != np.uint8:
        raise ValueError('RGB uint8 required')
    return np.ascontiguousarray(x)


class FrankaInputs:
    """Repack only. Normalize and tokenize real 10D state BEFORE padding to 32D."""

    def __call__(self, d):
        state = np.asarray(d['observation.state'], np.float32)
        if state.shape != (10,) or not np.isfinite(state).all():
            raise ValueError('10D finite state required')
        prompt = str(d['prompt'])
        if not prompt.strip():
            raise ValueError('Missing episode task prompt')
        base = rgb_hwc(d[CAMERA_KEYS[0]])
        wrist = rgb_hwc(d[CAMERA_KEYS[1]])
        out = dict(
            state=state,
            image={
                'base_0_rgb': base,
                'left_wrist_0_rgb': wrist,
                'right_wrist_0_rgb': np.zeros_like(base)
            },
            image_mask={
                'base_0_rgb': np.True_,
                'left_wrist_0_rgb': np.True_,
                'right_wrist_0_rgb': np.False_
            },
            prompt=prompt
        )
        if 'action' in d:
            action = np.asarray(d['action'], np.float32)
            if action.shape != (H, 7) or not np.isfinite(action).all():
                raise ValueError('16 x 7 finite actions required')
            out['actions'] = action
        return out


class FrankaOutputs:
    """Used AFTER official Unnormalize in the standard policy output chain.
 No second unnormalization here: only extract the physical 7 dimensions.
 """

    def __call__(self, d):
        x = np.asarray(d['actions'])
        if x.shape[-1] != 32 or not np.isfinite(x).all():
            raise ValueError('Expected finite model-width output')
        return {'actions': x[..., :7].astype(np.float32)}


def physical_action_loss(elementwise_loss):
    """Use in place of official train_pytorch.py losses.mean(); padding has no loss/gradient."""
    if elementwise_loss.ndim != 3 or elementwise_loss.shape[-2:] != (H, 32):
        raise ValueError('Expected unreduced [B,16,32] flow loss')
    return elementwise_loss[..., :7].mean()


class QualityWindowDataset:
    """Wrap BEFORE transforms. Original dataset rows are NEVER compressed or joined."""

    def __init__(self, dataset, arrays, episode_id, expected_prompt):
        self.dataset = dataset
        self.a = arrays
        self.episode_id = episode_id
        self.prompt = expected_prompt
        self.anchors = valid_anchors(arrays)
        if len(dataset) != len(arrays['grid_time_s']):
            raise ValueError('Episode row count mismatch; single-episode pilot only')

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, i):
        t = int(self.anchors[i])
        d = self.dataset[t]
        if int(d['episode_index']) != 0 or int(d['frame_index']) != t:
            raise ValueError('Original row identity mismatch')
        if not np.isclose(float(d['timestamp']), t / FPS, rtol=0, atol=1e-05):
            raise ValueError('Original grid time mismatch')
        if np.asarray(d.get('action_is_pad', False)).any():
            raise ValueError('Time padding forbidden')
        if not np.allclose(np.asarray(d['action']), self.a['action'][t:t + H], rtol=1e-06, atol=1e-09):
            raise ValueError('Action offset/content mismatch')
        # TaskFrom metadata is explicitly verified, never replaced by a global default.
        prompt = d.get('task', d.get('prompt'))
        if str(prompt) != self.prompt:
            raise ValueError('Task prompt mismatch')
        d = dict(d)
        d['prompt'] = self.prompt
        return d


def sha256(p):
    digest = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class PhysicalFloat32:

    def __call__(self, d):
        d = dict(d)
        for k in ('state', 'actions'):
            if k in d:
                d[k] = np.asarray(d[k], dtype=np.float32)
        return d
