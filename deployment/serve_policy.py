"""Warm up offline before opening the localhost-only policy service."""
import argparse
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import numpy as np
# Support both python -m deployment.<name> and direct script execution.
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "deployment"

from .policy_runtime import LocalPolicy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, default=Path(__file__).parent/"runtime")
    parser.add_argument("--warmup", type=Path, default=Path(__file__).parent/"samples/demo.npz")
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args()
    policy = LocalPolicy(args.runtime)
    with np.load(args.warmup, allow_pickle=False) as data:
        for _ in range(2):
            policy.predict(data, seed=42)
    metadata = dict(ready=True, checkpoint="step_00011400", state_dim=17,
                    action_dim=7, horizon=16, fps=24, gripper="binary",
                    action_representation="sequential-delta", warmed_up=True)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body):
            payload = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self.reply(200 if self.path == "/healthz" else 404,
                       metadata if self.path == "/healthz" else {"error": "unknown path"})

        def do_POST(self):
            if self.path != "/infer":
                self.reply(404, {"error": "unknown path"})
                return
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length < 8_000_000:
                self.reply(413, {"error": "invalid payload size"})
                return
            try:
                payload = self.rfile.read(length)
                start = time.monotonic()
                with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                    actions = policy.predict(data)
                    observation_id = int(data["observation_id"])
                self.reply(200, dict(observation_id=observation_id, actions=actions.tolist(),
                                     latency_ms=(time.monotonic()-start)*1000))
            except (ValueError, KeyError, OSError) as error:
                self.reply(422, {"error": str(error)})

    print("Policy warmed up. Listening on 127.0.0.1:"+str(args.port), flush=True)
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.serve_forever()

if __name__ == "__main__":
    main()
