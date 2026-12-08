"""Expose GLM-4.7 fused expert matrices as auditable Linear modules."""
import torch
from torch import nn


class LinearExperts(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.num_experts = original.num_experts
        self.act_fn = original.act_fn
        self.gate_up = nn.ModuleList()
        self.down = nn.ModuleList()
        for index in range(self.num_experts):
            for target, weight in [(self.gate_up, original.gate_up_proj[index]), (self.down, original.down_proj[index])]:
                layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
                layer.weight = nn.Parameter(weight.detach(), requires_grad=False)
                target.append(layer)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden_states)
        mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
        for index in (mask.sum((-1, -2)) > 0).nonzero().flatten().tolist():
            position, tokens = torch.where(mask[index])
            gate, up = self.gate_up[index](hidden_states[tokens]).chunk(2, -1)
            values = self.down[index](self.act_fn(gate) * up)
            values = values * top_k_weights[tokens, position, None]
            result.index_add_(0, tokens, values.to(result.dtype))
        return result


def expose_linear_experts(model):
    replacements = []
    for name, module in list(model.named_modules()):
        if type(module).__name__ == "Glm4MoeLiteNaiveMoe":
            model.set_submodule(name, LinearExperts(module))
            replacements.append(name)
    model._hif8_expert_adapters = replacements
    return replacements
