"""Atomic trainable checkpoints, strict experiment identity and exact step sampling."""
import os, json, random, shutil
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file, load_file
from adaptation import trainable_state as adapter_state, restore_trainable as restore_adapter


class StepSampler(torch.utils.data.Sampler):
    """Deterministic full-batch stream. Resume by microbatch index, no consumed RNG dependency."""

    def __init__(self, length, batch_size, start_batch=0, seed=42):
        if length < batch_size or batch_size < 1 or start_batch < 0:
            raise ValueError('Invalid sampler')
        self.length = length
        self.batch = batch_size
        self.start = start_batch
        self.seed = seed
        self.batches = length // batch_size

    def __iter__(self):
        epoch, offset = divmod(self.start, self.batches)
        while True:
            gen = torch.Generator().manual_seed(self.seed + epoch)
            order = torch.randperm(self.length, generator=gen).tolist()
            yield from order[offset * self.batch:self.batches * self.batch]
            epoch += 1
            offset = 0

    def __len__(self):
        return self.batches * self.batch


def rng_state():
    return dict(
        torch=torch.get_rng_state(),
        cuda=[torch.cuda.get_rng_state(0)] if torch.cuda.is_available() else [],
        python=random.getstate(),
        numpy=(
            *np.random.get_state()[:1],
            np.random.get_state()[1].tolist(),
            *np.random.get_state()[2:]
        )
    )


def set_rng(x):
    torch.set_rng_state(x['torch'])
    random.setstate(x['python'])
    n = x['numpy']
    np.random.set_state((n[0], np.asarray(n[1], np.uint32), *n[2:]))
    if x['cuda']:
        torch.cuda.set_rng_state(x['cuda'][0], device=0)


def save_checkpoint(path, model, optimizer, step, contract, assets_dir=None):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(path.name + '.partial')
    tmp.mkdir(parents=True, exist_ok=False)
    if assets_dir is not None:
        shutil.copytree(assets_dir, tmp / 'assets')
    save_file(adapter_state(model), str(tmp / 'trainable.safetensors'))
    torch.save(
        dict(optimizer=optimizer.state_dict(), rng=rng_state(), step=step),
        tmp / 'training_state.pt'
    )
    (tmp / 'contract.json').write_text(json.dumps(contract, sort_keys=True, indent=2))
    os.replace(tmp, path)


def load_checkpoint(path, model, optimizer, contract):
    path = Path(path)
    if json.loads((path / 'contract.json').read_text()) != contract:
        raise ValueError('Resume contract differs: base, code, split, norm, LoRA or hyperparameters')
    restore_adapter(model, load_file(str(path / 'trainable.safetensors')))
    s = torch.load(path / 'training_state.pt', map_location='cpu', weights_only=True)
    optimizer.load_state_dict(s['optimizer'])
    set_rng(s['rng'])
    return int(s['step'])
