"""Mixed LoRA and full action-expert training with fixed validation windows."""
import argparse
import json
import math
import random
import time
import shutil
from pathlib import Path
import full_runtime as rt
import torch
import numpy as np
from core import physical_action_loss, REV, LEROBOT_REV
from full_state import StepSampler, save_checkpoint, load_checkpoint
from full_management import register_checkpoint
from adaptation import parameter_group


def weight_digest(model):
    import hashlib
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def lr_at(step, cfg):
    warmup = min(1.0, (step + 1) / max(cfg['warmup'], 1))
    progress = max(0, step - cfg['warmup']) / max(1, cfg['steps'] - cfg['warmup'])
    decay = 0.1 + 0.45 * (1 + math.cos(math.pi * progress))
    return cfg['lr'] * warmup * decay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume')
    parser.add_argument('--output')
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    import os
    os.environ['BINARY_EXPERIMENT'] = cfg['binary_experiment']
    os.environ['HISTORY_EXPERIMENT'] = cfg['history_experiment']
    os.environ['HISTORY_ARM'] = cfg['history_arm']
    if cfg['model'] != 'pi05' or cfg['micro_batch'] != 8 or cfg['accumulation'] != 1 or (cfg['action_horizon'] != 16) or (cfg['physical_action_dim'] != 7):
        raise ValueError('Frozen pi05/microbatch8/accum1/H16/7D contract changed')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Single GPU only')
    target = rt.setup(cfg['dataset'])
    rt.accepted_contract(target)
    out = Path(args.output or cfg['run_output'])
    if out.exists() and (not args.resume):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    raw, quality, mapped, data, model_cfg = rt.build(target, 'train')
    _, vq, vm, vd, _ = rt.build(target, 'validation', raw=raw)
    ids = rt.frozen_indices(cfg['validation_index'], vq)
    model, lora, base_sha = rt.restore_model(model_cfg, target, cfg['base'], gradients=True)
    rt.atomic_json(out / 'parameter_inventory.json', lora)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=0.0)
    sources = [
        *Path(__file__).parent.glob('*.py'),
        *rt.ROOT.joinpath('binary_training_v1').glob('*.py'),
        *rt.ROOT.joinpath('history_experiment').glob('*.py'),
        *rt.ROOT.joinpath('formal_training').glob('*.py'),
        *rt.ROOT.joinpath('franka_training').glob('*.py'),
        rt.ROOT / 'data_adapter/core.py',
        rt.ROOT / 'data_preparation/loader.py'
    ]
    contract = {
        'openpi': REV,
        'lerobot': LEROBOT_REV,
        'base_sha256': base_sha,
        'split_sha256': rt.sha256(target / 'split_manifest.csv'),
        'original_norm_sha256': rt.sha256(target / 'norm_stats.json'),
        'norm_sha256': rt.sha256(rt.input_norm_path()),
        'history_contract_sha256': rt.sha256(rt.experiment() / 'artifacts/history_contract.json'),
        'binary_contract_sha256': rt.sha256(rt.experiment_binary() / 'artifacts/binary_contract.json'),
        'validation_index_sha256': rt.sha256(cfg['validation_index']),
        'lora': lora,
        'config': {k: v for k, v in cfg.items() if k != 'run_output'},
        'action_loss': 'mean B,H,first7; no loss on padding',
        'code_sha256': {str(p.relative_to(rt.ROOT)): rt.sha256(p) for p in sorted(sources)}
    }
    step = load_checkpoint(args.resume, model, optimizer, contract) if args.resume else 0
    base_before = weight_digest(model)
    import hashlib
    adapter_digest = hashlib.sha256()
    for name, p in model.named_parameters():
        if p.requires_grad:
            adapter_digest.update(name.encode())
            adapter_digest.update(p.detach().cpu().numpy().tobytes())
    rt.atomic_json(
        out / f'adapter_start_{step:08d}.json',
        {'sha256': adapter_digest.hexdigest(), 'step': step, 'arm': cfg['history_arm']}
    )
    assets = out / 'assets'
    assets.mkdir(exist_ok=True)
    for path in [
        rt.experiment_binary() / 'artifacts/binary_contract.json',
        rt.input_norm_path(),
        rt.experiment() / 'artifacts/history_contract.json',
        target / 'split_manifest.csv',
        target / 'dataset_contract.json',
        Path(cfg['validation_index']),
        Path(args.config)
    ]:
        dest = assets / path.name
        if dest.exists() and rt.sha256(dest) != rt.sha256(path):
            raise ValueError('Run asset changed: ' + path.name)
        if not dest.exists():
            shutil.copy2(path, dest)
    rt.atomic_json(assets / 'code_snapshot.json', contract['code_sha256'])
    rt.atomic_json(out / 'run_contract.json', contract)
    rt.atomic_json(
        out / f'runtime_from_step_{step:08d}.json',
        {
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0),
            'resume': args.resume,
            'starting_step': step,
            'base_digest': base_before,
            'model': 'pi05',
            'base': 'pi05_base'
        }
    )
    sampler = StepSampler(len(mapped), cfg['micro_batch'], step * cfg['accumulation'], cfg['seed'])
    stream = iter(rt.official_batches(mapped, data, cfg['micro_batch'], None, sampler))
    end = min(cfg['steps'], args.stop_after or cfg['steps'])
    if end <= step or end % cfg['save_every']:
        raise ValueError('Review stop must be a new checkpoint boundary')
    log = (out / 'metrics.jsonl').open('a')

    def record(r):
        log.write(json.dumps(r, allow_nan=False) + '\n')
        log.flush()
        print(json.dumps(r), flush=True)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    while step < end:
        begin = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        lr = lr_at(step, cfg)
        for group in optimizer.param_groups:
            group['lr'] = lr
        total = 0.0
        for _ in range(cfg['accumulation']):
            obs, actions = rt.move(*next(stream))
            loss = physical_action_loss(model(obs, actions))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss; stop')
            (loss / cfg['accumulation']).backward()
            total += float(loss.detach()) / cfg['accumulation']
        if any((p.grad is not None for p in model.parameters() if not p.requires_grad)):
            raise ValueError('Frozen base unexpectedly has gradients')
        # Reduce on device, avoiding a CPU/GPU synchronization per weight tensor.
        sums = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                group = parameter_group(name)
                squared = param.grad.detach().float().square().sum()
                sums[group] = sums.get(group, 0.0) + squared
        group_grad = {group: float(value) for group, value in sums.items()}
        if not all((group_grad.get(k, 0) > 0 for k in ['full_action', 'vlm_lora'])):
            raise ValueError('Missing learning signal in requested groups')
        grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
        if grad <= 0:
            raise ValueError('No adapter gradients')
        optimizer.step()
        torch.cuda.synchronize()
        step += 1
        record({
            'step': step,
            'train_loss_7d': total,
            'grad_norm': grad,
            'group_grad_squared': group_grad,
            'lr': lr,
            'seconds': time.perf_counter() - begin,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved()
        })
        if step % cfg['validate_every'] == 0:
            begin = time.perf_counter()
            val = rt.flow_validation(model, vm, vq, vd, ids, out / f'validation_{step:08d}.json')
            record({'step': step, 'validation': val, 'validation_seconds': time.perf_counter() - begin})
        if step % cfg['save_every'] == 0:
            if step % cfg['validate_every']:
                raise ValueError('Checkpoint must have matching validation')
            if weight_digest(model) != base_before:
                raise ValueError('Frozen base weights changed')
            begin = time.perf_counter()
            checkpoint = out / f'step_{step:08d}'
            save_checkpoint(checkpoint, model, optimizer, step, contract, assets_dir=assets)
            register_checkpoint(out, checkpoint, step, val)
            record({
                'step': step,
                'checkpoint': str(checkpoint),
                'save_seconds': time.perf_counter() - begin
            })
            rt.atomic_json(
                out / 'status.json',
                {
                    'status': 'TRAINING_COMPLETE' if step == cfg['steps'] else 'TRAINING',
                    'step': step,
                    'planned_steps': cfg['steps'],
                    'schedule_total_steps': cfg['steps'],
                    'base_unchanged_verified': True
                }
            )
    log.close()
if __name__ == '__main__':
    main()
