"""Independent PyTorch LoRA for the pinned OpenPI architecture. No PEFT dependency."""
import math, re
import torch
from torch import nn
TARGET = re.compile('paligemma_with_expert\\.(?:paligemma\\.model\\.language_model|gemma_expert\\.model)\\.layers\\.\\d+\\.(?:self_attn\\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\\.(?:gate_proj|up_proj|down_proj))$')


class LoRALinear(nn.Module):

    def __init__(self, base, rank=16, alpha=16.0, dropout=0.0):
        super().__init__()
        if not isinstance(base, nn.Linear) or rank < 1:
            raise ValueError('Expected Linear and positive rank')
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(
            rank,
            base.in_features,
            device=base.weight.device,
            dtype=torch.float32
        ))
        self.lora_B = nn.Parameter(torch.zeros(
            base.out_features,
            rank,
            device=base.weight.device,
            dtype=torch.float32
        ))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        res = torch.nn.functional.linear(
            torch.nn.functional.linear(self.drop(x).float(), self.lora_A),
            self.lora_B
        ) * self.scale
        return y + res.to(y.dtype)


def inject(model, rank=16, alpha=16.0, dropout=0.0, expected_layers=18):
    model.requires_grad_(False)
    names = [n for n, m in model.named_modules() if TARGET.fullmatch(n) and isinstance(m, nn.Linear)]
    if len(names) != 2 * expected_layers * 7:
        raise ValueError(f'Unexpected LoRA target count: {len(names)}')
    for name in names:
        parent_name, leaf = name.rsplit('.', 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, leaf, LoRALinear(getattr(parent, leaf), rank, alpha, dropout))
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if len(params) != len(names) * 2 or any((not n.endswith(('.lora_A', '.lora_B')) for n in params)):
        raise ValueError('Base weight not frozen')
    return dict(
        targets=names,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        trainable_parameters=sum((p.numel() for p in params.values())),
        trainable_tensors=len(params)
    )


def adapter_state(model):
    return {
        n: p.detach().cpu().contiguous().clone() for n,
        p in model.named_parameters() if n.endswith(('.lora_A', '.lora_B'))
    }


def restore_adapter(model, state):
    expected = {n: p for n, p in model.named_parameters() if n.endswith(('.lora_A', '.lora_B'))}
    if set(state) != set(expected):
        raise ValueError('Adapter key mismatch')
    with torch.no_grad():
        for n, p in expected.items():
            if state[n].shape != p.shape or not torch.isfinite(state[n]).all():
                raise ValueError('Invalid adapter tensor ' + n)
            p.copy_(state[n])
