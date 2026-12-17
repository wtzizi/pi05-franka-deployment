import argparse, json, os
from pathlib import Path
import numpy as np, torch
import full_runtime as rt
from torch.utils.data import Subset
from core import unnormalize
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.replay import relative_motion, window_errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    c = json.loads(Path(a.config).read_text())
    os.environ.update(
        BINARY_EXPERIMENT=c['binary_experiment'],
        HISTORY_EXPERIMENT=c['history_experiment'],
        HISTORY_ARM='state17'
    )
    out = Path(a.output)
    out.mkdir(exist_ok=False)
    target = rt.setup(c['dataset'])
    _, q, mapped, data, mc = rt.build(target, 'validation')
    ids = rt.frozen_indices(c['validation_index'], q)
    model, _, _ = rt.restore_model(mc, target, c['base'], a.checkpoint)
    stats = json.loads(rt.input_norm_path().read_text())['norm_stats']['actions']
    records = []
    for i, (obs, _) in zip(ids, rt.official_batches(Subset(mapped, ids), data, 1, len(ids)), strict=True):
        _, eid, t, _ = q.ids[i]
        obs = rt.move(obs, torch.zeros(1, 16, 32))[0]
        with torch.no_grad(), torch.random.fork_rng(devices=[0]):
            torch.manual_seed(rt.seed_for(eid, t))
            pred = model.sample_actions('cuda', obs, num_steps=10)
        pr = unnormalize(pred[0, :, :7].float().cpu().numpy(), stats)
        gt = q.a[eid]['action'][t:t + 16].copy()
        gt[:, 6] = q.labels[eid][t + 1:t + 17]
        states = q.a[eid]['observation_state'][t:t + 17]
        position, rotation = relative_motion(states)
        errors = window_errors(pr[None], gt[None], position[None], rotation[None])
        metrics = dict(tcp_position_rmse_m=float(errors["rmse_mm"][0]) / 1000,
                       tcp_final_position_error_m=float(errors["final_mm"][0]) / 1000,
                       tcp_rotation_mean_rad=float(errors["angle_rad"][0]))
        records.append(dict(
            episode=eid,
            anchor=t,
            first_binary_correct=bool((pr[0, 6] >= 0.5) == gt[0, 6]),
            chunk_binary_accuracy=float(((pr[:, 6] >= 0.5) == gt[:, 6]).mean()),
            binary_raw_mae=float(abs(pr[:, 6] - gt[:, 6]).mean()),
            **metrics
        ))
        np.savez_compressed(
            out / f'{eid}_{t:06d}.npz',
            predicted=pr,
            expected=gt,
            reference_states=q.a[eid]['observation_state'][t:t + 17]
        )
    rt.atomic_json(
        out / 'summary.json',
        dict(
            checkpoint=a.checkpoint,
            windows=records,
            label_type='feedback-derived binary proxy; not true command labels',
            test_used=False,
            robot_control=False
        )
    )



if __name__ == "__main__":
    main()
