"""Pinned step-11400 policy with the training preprocessing and loader."""
import json
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
from .observation import state17

STEP = "experiments/vlm_lora_expert_full_b8_v2r1/run/step_00011400"
WEIGHT_SHA = "a46b004dd818d5f85d939215213b7cea5d97c7628aa355d71d7413054b015ba1"

class LocalPolicy:
    def __init__(self, root):
        root = Path(root).resolve()
        project = root / "project"
        checkpoint = root / STEP
        vendor = project / "data_adapter/vendor"
        sys.path[:0] = [str(project / "vlm_expert_full_v2r1"), str(vendor / "openpi/src"),
                       str(vendor / "openpi/packages/openpi-client/src"), str(vendor / "lerobot")]
        os.environ.update(JAX_PLATFORMS="cpu", OPENPI_DATA_HOME=str(project / "data_adapter/output/openpi_cache"))
        import full_runtime as rt
        import jax
        import torch
        from core import PhysicalFloat32, unnormalize
        from hist_runtime import Inputs17
        from openpi import transforms
        from openpi.models.model import Observation
        from openpi.models.pi0_config import Pi0Config
        from openpi.shared.normalize import deserialize_json
        from openpi.training.config import ModelTransformFactory

        config = Pi0Config(pi05=True, action_horizon=16, action_dim=32,
                           discrete_state_input=True, pytorch_compile_mode=None)
        if rt.sha256(checkpoint / "trainable.safetensors") != WEIGHT_SHA:
            raise ValueError("checkpoint hash differs from selected step 11400")
        norm = (checkpoint / "assets/norm_stats.json").read_text()
        self.pipeline = transforms.compose([
            Inputs17(), transforms.Normalize(deserialize_json(norm), use_quantiles=True),
            PhysicalFloat32(), *ModelTransformFactory()(config).inputs])
        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary) / "artifacts").symlink_to(checkpoint / "assets", target_is_directory=True)
            os.environ["BINARY_EXPERIMENT"] = temporary
            self.model, _, _ = rt.restore_model(config, None, root / "checkpoints/pi05_base_pytorch", checkpoint)
        self.stats = json.loads(norm)["norm_stats"]["actions"]
        self.jax, self.torch = jax, torch
        self.Observation, self.unnormalize = Observation, unnormalize

    def predict(self, data, seed=None):
        torch = self.torch
        state = state17(data["prev"], data["curr"])
        batch = self.pipeline({
            "observation.state": state, "observation.images.external": data["external"],
            "observation.images.wrist": data["wrist"], "prompt": str(data["prompt"])})
        tensors = self.jax.tree.map(lambda x: torch.from_numpy(np.stack([x])), batch)
        observation = self.jax.tree.map(lambda x: x.to("cuda"), self.Observation.from_dict(tensors))
        with torch.inference_mode():
            if seed is not None:
                torch.manual_seed(seed)
            raw = self.model.sample_actions("cuda", observation, num_steps=10)
        actions = self.unnormalize(raw[0, :, :7].float().cpu().numpy(), self.stats)
        if actions.shape != (16, 7) or not np.isfinite(actions).all():
            raise ValueError("invalid policy output")
        return actions
