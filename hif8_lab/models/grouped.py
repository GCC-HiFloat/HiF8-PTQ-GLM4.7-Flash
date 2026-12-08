"""Evaluation-only grouped GEMM over weights prepared by the eager Linear path."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import torch_npu

from hif8_lab.quantization.batching import sample_batch_shape
from hif8_lab.quantization.formats import fake_quantize_grouped
from .experts import LinearExperts


class GroupedExperts:
    def __init__(self, owner, projections, act_fn, backend="torch", name=None, *,
                 collect=None, quantize_activations=fake_quantize_grouped):
        self.name = name
        self.collect = collect
        self.quantize_activations = quantize_activations
        self.act_fn = act_fn
        self.backend = backend
        self.weights, self.scales, self.configs, self.rotations, self.rules = [], [], [], [], []
        self.num_experts = len(projections[0])
        for index, layers in enumerate(projections):
            name = f"_hif8_grouped_weight_{index}"
            if not hasattr(owner, name):
                with torch.inference_mode(False):
                    packed = torch.stack([layer.weight.detach() for layer in layers])
                    owner.register_buffer(name, packed, persistent=False)
                    for layer, weight in zip(layers, packed):
                        layer.weight.data = weight
            self.weights.append(getattr(owner, name).transpose(-1, -2))
            self.configs.append(getattr(layers[0], "_hif8_config", None))
            self.rotations.append(getattr(layers[0], "_hif8_input_rotation", None))
            smooth = None
            if any(hasattr(layer, "_hif8_smooth_scale") for layer in layers):
                smooth = torch.stack([
                    layer._hif8_smooth_scale if hasattr(layer, "_hif8_smooth_scale")
                    else layer.weight.new_ones(layer.in_features)
                    for layer in layers
                ])
            self.scales.append(smooth)
            expert_rules = [getattr(layer, "_hif8_activation_rule", None) for layer in layers]
            if any(rule is not None for rule in expert_rules):
                if any(rule is None for rule in expert_rules):
                    raise ValueError("Expert activation rules must cover every expert")
                device = layers[0].weight.device
                self.rules.append({key: torch.tensor([rule[key] for rule in expert_rules],
                                                     device=device, dtype=torch.float32)
                                   for key in ("scaling", "alpha", "center")})
            else:
                self.rules.append(None)

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        num_tokens, hidden_dim = hidden_states.shape
        top_k = top_k_index.shape[-1]
        expert_ids = top_k_index.flatten()
        modes = {c.activation_batch_mode for c in self.configs if c is not None}
        if len(modes) > 1:
            raise ValueError("Expert projections must share their activation batch mode")
        batch, length = 1, None
        quantization_ids = expert_ids
        shape = sample_batch_shape.get()
        if modes == {"per_sample"}:
            if shape is None or shape[0] * shape[1] != num_tokens:
                raise ValueError("Expert routing does not match the current sample batch")
            batch, length = shape
        elif shape is not None and shape[0] * shape[1] == num_tokens:
            # Restored experts keep the quantized path's sample-major grouping; only quantization is off.
            batch, length = shape
        if batch > 1:
            quantization_ids = expert_ids * batch + torch.arange(expert_ids.numel(), device=expert_ids.device) // (top_k * length)
        # The NPU route uses FP32 sort; the small integer IDs are exactly representable.
        float_ids = quantization_ids.float()
        order = (float_ids if self.backend == "npu" else quantization_ids).argsort()
        groups = expert_ids[order]
        quantization_groups = quantization_ids[order]
        group_count = self.num_experts * batch
        quantization_counts = torch.histc(float_ids, bins=group_count, min=0, max=group_count - 1).to(torch.int32)
        counts = quantization_counts if batch == 1 else quantization_counts.reshape(self.num_experts, batch).sum(1, dtype=torch.int32)
        offsets = counts.cumsum(0, dtype=torch.int64 if self.backend == "npu" else torch.int32)
        values = hidden_states[order // top_k]
        slots, group_shape = None, None
        granularities = {config.activation_granularity for config in self.configs if config is not None}
        if granularities & {"per_channel", "per_tensor"}:
            capacity = int(quantization_counts.max().item())
            starts = quantization_counts.cumsum(0, dtype=torch.int32) - quantization_counts
            slots = quantization_groups * capacity + torch.arange(order.numel(), device=order.device) - starts[quantization_groups]
            group_shape = group_count, capacity

        def project(index, inputs):
            if self.collect is not None:
                self.collect(self.name, index, inputs, groups)
            if self.rotations[index] is not None:
                inputs = self.rotations[index](inputs)
            config = self.configs[index]
            if config is not None:
                smooth = self.scales[index]
                if smooth is not None:
                    inputs = (inputs.float() / smooth[groups].float()).to(inputs.dtype)
                inputs = self.quantize_activations(
                    inputs, config.format, config.activation_granularity,
                    groups if config.activation_granularity in {"per_token", "per_group"} else quantization_groups,
                    slots, group_shape,
                    asymmetric=config.activation_mode == "asymmetric",
                    scaling=config.activation_scaling, std_multiplier=config.activation_std_multiplier,
                    group_size=config.activation_group_size,
                    rules=self.rules[index],
                )
            if self.backend == "npu":
                return torch_npu.npu_grouped_matmul(
                    [inputs], [self.weights[index]], group_list=offsets,
                    split_item=3, group_type=0, group_list_type=0,
                )[0]
            return torch._grouped_mm(inputs, self.weights[index], offs=offsets)

        if len(self.weights) == 2:
            gate, up = project(0, values).chunk(2, -1)
        else:
            gate, up = project(0, values), project(1, values)
        outputs = project(len(self.weights) - 1, self.act_fn(gate) * up)
        outputs = outputs * top_k_weights.flatten()[order, None]
        restored = torch.empty_like(outputs)
        restored[order] = outputs
        return restored.view(num_tokens, top_k, hidden_dim).sum(1).to(hidden_states.dtype)


@contextmanager
def grouped_expert_eval(model, backend="torch", *, collect=None, quantize_activations=fake_quantize_grouped):
    """Keep calibration hooks on eager modules; switch only the evaluation forward."""
    if backend not in {"torch", "npu"}:
        raise ValueError(f"Unsupported grouped backend: {backend}")
    backends = {}
    with ExitStack() as stack:
        for name, module in model.named_modules():
            if not isinstance(module, LinearExperts):
                continue
            adapter = GroupedExperts(module, [module.gate_up, module.down], module.act_fn, backend, name,
                                      collect=collect, quantize_activations=quantize_activations)
            stack.enter_context(patch.object(module, "forward", adapter))
            backends[name] = "torch_npu.npu_grouped_matmul" if backend == "npu" else "torch._grouped_mm"
        yield backends
