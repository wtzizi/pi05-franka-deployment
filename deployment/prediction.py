"""Transport for both blocking inference and one-chunk prefetch."""
import io
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class Prediction:
    sequence: int
    captured: float
    prompt: str
    previous: np.ndarray
    current: np.ndarray
    actions: np.ndarray
    latency_ms: float


def infer_next(session, path, after_time, after_id, frame, stop, expires, timeout):
    """Read a single atomic snapshot and forward the original NPZ bytes.

    The image arrays are only decoded by the policy server. This client reads
    just the metadata and two states needed to decode the response.
    """
    while not stop.is_set():
        if time.monotonic() >= expires:
            raise RuntimeError("fresh observation unavailable")
        if not path.exists():
            stop.wait(0.005)
            continue
        payload = path.read_bytes()
        with np.load(io.BytesIO(payload), allow_pickle=False) as sample:
            captured = float(sample["captured_monotonic"])
            sequence = int(sample["observation_id"])
            age = time.monotonic() - captured
            if captured <= after_time or sequence <= after_id or not 0 <= age <= 0.1:
                stop.wait(0.005)
                continue
            if str(sample["tool_frame"]) != frame:
                raise RuntimeError("observation TCP contract mismatch")
            previous, current = sample["prev"], sample["curr"]
            prompt = str(sample["prompt"])

        response = session.post("http://127.0.0.1:8011/infer", data=payload, timeout=timeout)
        response.raise_for_status()
        result = response.json()
        if result["observation_id"] != sequence:
            raise RuntimeError("prediction identity mismatch")
        return Prediction(sequence, captured, prompt, previous, current,
                          np.asarray(result["actions"]), result["latency_ms"])
    return None
