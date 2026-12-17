from pathlib import Path
import sys, json, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'binary_training_v1'))
from binary_runtime import build, frozen_indices, experiment_binary, input_norm_path
from hist_runtime import experiment
from runtime import atomic_json, flow_validation, move, seed_for
from loader import setup, accepted_contract, official_batches
from core import sha256
from adaptation import inject, restore_trainable
from model import FrankaPi05


class MixedModel(FrankaPi05):

    def forward(self, *args, **kwargs):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return super().forward(*args, **kwargs)

    def sample_actions(self, *args, **kwargs):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return super().sample_actions(*args, **kwargs)


def restore_model(cfg, target, base, checkpoint=None, gradients=False):
    from verify_base import verify_base_header
    from safetensors.torch import load_model, load_file
    verify_base_header(base, ROOT / 'franka_training/output/architecture_shapes.json')
    base_sha = sha256(Path(base) / 'model.safetensors')
    model = MixedModel(cfg)
    load_model(model, str(Path(base) / 'model.safetensors'), strict=True, device='cpu')
    model.to('cuda')
    adapt = inject(model)
    if checkpoint:
        c = json.loads((Path(checkpoint) / 'contract.json').read_text())
        for key, value in [
            ('base_sha256', base_sha),
            ('norm_sha256', sha256(input_norm_path())),
            ('binary_contract_sha256', sha256(experiment_binary() / 'artifacts/binary_contract.json'))
        ]:
            if c[key] != value:
                raise ValueError('Full checkpoint identity mismatch ' + key)
        if c['lora'] != adapt:
            raise ValueError('Adaptation inventory mismatch')
        restore_trainable(model, load_file(str(Path(checkpoint) / 'trainable.safetensors')))
    if gradients:
        model.gradient_checkpointing_enable()
        model.train()
    else:
        model.eval()
    return (model, adapt, base_sha)
