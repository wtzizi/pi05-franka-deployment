import sys
import unittest
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'franka_training'))
from torch import nn
from adaptation import inject, trainable_state, restore_trainable


class TestScope(unittest.TestCase):

    def test_lora_starts_at_base_and_routes_gradients(self):
        from lora import LoRALinear
        linear = nn.Linear(4, 2)
        adapter = LoRALinear(linear, rank=2)
        x = torch.eye(4)
        torch.testing.assert_close(adapter(x), linear(x))
        adapter(x).square().mean().backward()
        self.assertIsNone(linear.weight.grad)
        self.assertGreater(adapter.lora_B.grad.abs().sum().item(), 0)

    def test_scope_and_full_state(self):
        m = nn.Module()
        m.paligemma_with_expert = nn.Module()
        p = m.paligemma_with_expert
        p.paligemma = nn.Module()
        p.paligemma.model = nn.Module()
        p.paligemma.model.language_model = nn.Module()
        p.paligemma.model.language_model.layers = nn.ModuleList()
        for _ in range(18):
            l = nn.Module()
            l.self_attn = nn.Module()
            l.mlp = nn.Module()
            for n in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
                setattr(l.self_attn, n, nn.Linear(2, 2))
            for n in ['gate_proj', 'up_proj', 'down_proj']:
                setattr(l.mlp, n, nn.Linear(2, 2))
            p.paligemma.model.language_model.layers.append(l)
        p.paligemma.model.vision_tower = nn.Linear(2, 2)
        p.gemma_expert = nn.Module()
        p.gemma_expert.model = nn.Linear(2, 2)
        p.gemma_expert.lm_head = nn.Linear(2, 2)
        for n in ['action_in_proj', 'action_out_proj', 'time_mlp_in', 'time_mlp_out']:
            setattr(m, n, nn.Linear(2, 2))
        meta = inject(m)
        self.assertEqual(len(meta['vlm_targets']), 126)
        self.assertTrue(p.gemma_expert.model.weight.requires_grad)
        self.assertFalse(p.gemma_expert.lm_head.weight.requires_grad)
        self.assertFalse(p.paligemma.model.vision_tower.weight.requires_grad)
        saved = trainable_state(m)
        self.assertIn('action_out_proj.weight', saved)
        self.assertIn('paligemma_with_expert.gemma_expert.model.weight', saved)
        with torch.no_grad():
            m.action_out_proj.weight.add_(1)
            p.gemma_expert.model.weight.add_(2)
        restore_trainable(m, saved)
        self.assertTrue(torch.equal(m.action_out_proj.weight, saved['action_out_proj.weight']))
        self.assertTrue(torch.equal(
            p.gemma_expert.model.weight,
            saved['paligemma_with_expert.gemma_expert.model.weight']
        ))
        with self.assertRaises(ValueError):
            restore_trainable(m, {})
if __name__ == '__main__':
    unittest.main()
