"""VLM language LoRA + FULL action transformer/projections. Vision frozen."""
import re,torch
from torch import nn
from lora import LoRALinear
VLM=re.compile(r'paligemma_with_expert\.paligemma\.model\.language_model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))$')
FULL_PREFIXES=('paligemma_with_expert.gemma_expert.model.','action_in_proj.','action_out_proj.','time_mlp_in.','time_mlp_out.')
def inject(model):
 model.requires_grad_(False)
 targets=[n for n,m in model.named_modules()if VLM.fullmatch(n)and isinstance(m,nn.Linear)]
 if len(targets)!=18*7:raise ValueError('Unexpected VLM target count')
 for n in targets:
  par,leaf=n.rsplit('.',1);parent=model.get_submodule(par);setattr(parent,leaf,LoRALinear(getattr(parent,leaf),16,16.,0.))
 for n,p in model.named_parameters():
  if n.startswith(FULL_PREFIXES):p.data=p.data.float();p.requires_grad_(True)
 inventory=[];counts={}
 for n,p in model.named_parameters():
  group='full_action'if n.startswith(FULL_PREFIXES)else 'vlm_lora'if n.endswith(('.lora_A','.lora_B'))else 'frozen'
  if p.requires_grad!=(group!='frozen'):raise ValueError('Parameter freeze mismatch '+n)
  if 'gemma_expert' in n and 'lora_'in n:raise ValueError('Expert must not have LoRA')
  if p.requires_grad and p.dtype!=torch.float32:raise ValueError('Trainables require FP32 master weights')
  counts[group]=counts.get(group,0)+p.numel();inventory.append(dict(name=n,shape=list(p.shape),dtype=str(p.dtype),trainable=p.requires_grad,group=group))
 return dict(strategy='vlm_language_lora_expert_full_v2',rank=16,alpha=16,dropout=0,vlm_targets=targets,counts=counts,inventory=inventory,note='Unused expert lm_head frozen because flow policy never invokes it; all expert.model parameters, adaRMSNorm, action projections and time MLP train. FP32 trainables/AdamW states, BF16 autocast.')
def trainable_state(model):return {n:p.detach().cpu().contiguous().clone()for n,p in model.named_parameters()if p.requires_grad}
def restore_trainable(model,state):
 expected={n:p for n,p in model.named_parameters()if p.requires_grad}
 if set(expected)!=set(state):raise ValueError('Full trainable checkpoint keys mismatch')
 with torch.no_grad():
  for n,p in expected.items():
   if p.shape!=state[n].shape or not torch.isfinite(state[n]).all():raise ValueError('Invalid trainable tensor '+n)
   p.copy_(state[n])
