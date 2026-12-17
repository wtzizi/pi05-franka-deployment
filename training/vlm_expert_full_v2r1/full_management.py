"""Atomic Best/Latest pointers to complete checkpoints; never delete a checkpoint."""
import json
from pathlib import Path
from runtime import atomic_json


def register_checkpoint(run, checkpoint, step, validation):
    run, checkpoint = (Path(run), Path(checkpoint))
    for name in ['trainable.safetensors', 'training_state.pt', 'contract.json']:
        if not (checkpoint / name).is_file():
            raise ValueError(f'Incomplete checkpoint: {name}')
    record = {
        'step': step,
        'checkpoint': checkpoint.name,
        'validation_loss_7d': validation['mean_loss_7d'],
        'selection_basis': 'provisional fixed matched-history validation subset; full validation pending'
    }
    registry = run / 'checkpoint_registry.json'
    entries = json.loads(registry.read_text()) if registry.exists() else []
    if any((r['step'] == step for r in entries)):
        raise ValueError('Checkpoint already registered')
    entries.append(record)
    atomic_json(registry, entries)
    atomic_json(run / 'latest.json', record)
    atomic_json(run / 'best.json', min(entries, key=lambda r: (r['validation_loss_7d'], r['step'])))
    return record
