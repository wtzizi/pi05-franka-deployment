"""Summarize deployment telemetry, not task success. No robot connections."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def summarize(path):
    rows = json.loads(path.read_text())
    targets = [r for r in rows if r.get('event') == 'target' and r.get('executed')]
    predictions = [r for r in rows if r.get('event') == 'prediction']
    if not targets or not predictions:
        raise ValueError(f'{path.name}: missing executed targets or predictions')
    errors = [1000 * math.dist(r['command'][:3], r['measured'][:3]) for r in targets]
    return {
        'log': path.name, 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'target_span_s': targets[-1]['at'] - targets[0]['at'],
        'predictions': len(predictions), 'executed_targets': len(targets),
        'median_inference_latency_ms': statistics.median(r['latency_ms'] for r in predictions),
        'median_translation_tracking_error_mm': statistics.median(errors),
        'max_translation_tracking_error_mm': max(errors),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', type=Path, nargs='+')
    args = parser.parse_args()
    print(json.dumps({'scope': 'historical deployment telemetry; no task-success labels',
                      'runs': [summarize(p) for p in args.logs]}, indent=2))
