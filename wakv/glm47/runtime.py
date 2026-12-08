"""Reuse mentor GLM47 layer graphs with legacy A1 and independent KC rules."""
from collections import Counter
from contextlib import ExitStack, contextmanager
import gc
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

from hif8_lab.models import grouped
from hif8_lab.quantization import formats, hif8_kernels
from .. import hif8_tilelang_prefill as packed
from .. import kv_quantization
from ..fast_reference import fast_reference
from ..model import memory, sync
from .layer_graph import layer_graph
from .kv import quantized_kv


def quantize_activations(x, format, granularity, groups, slots, group_shape, *, asymmetric=False,
                         scaling="amax", std_multiplier=1.0, group_size=None, rules=None):
    if granularity == "per_group" and rules is None:
        return formats.fake_quantize(x, format, granularity, axis=-1, asymmetric=asymmetric,
                                     scaling=scaling, std_multiplier=std_multiplier, group_size=group_size)
    return formats.fake_quantize_grouped(x, format, granularity, groups, slots, group_shape,
                                         asymmetric=asymmetric, scaling=scaling, std_multiplier=std_multiplier,
                                         group_size=group_size, rules=rules)


class Runtime:
    def __init__(self, model, rules):
        self.model, self.rules = model, rules
        self.enabled, self.in_segment, self.generation = False, False, False
        self.verify = False
        self.calls, self.scalars = Counter(), {}
        self.decode = None
        self.graph_reports = []

    def __enter__(self):
        self.stack = ExitStack()
        self.stack.enter_context(fast_reference())
        self.reference = formats.quantize_rows_rule
        self.stack.enter_context(patch.object(formats, "quantize_rows_rule", self.rule))
        self.stack.enter_context(patch.object(kv_quantization, "quantize_rows_rule", self.rule))
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def scalar(self, value, device, rows):
        key = str(device), float(value)
        if key not in self.scalars:
            with torch.inference_mode(False), torch.no_grad():
                self.scalars[key] = torch.tensor(value, device=device, dtype=torch.float32)
        return self.scalars[key].expand(rows)

    def rule(self, x, scaling, alpha, center_mode, format, group_size=None, clip=1.0, amax_target=None):
        args = x, scaling, alpha, center_mode, format, group_size
        if self.enabled and self.verify:
            self.verify = False
            try:
                result = self.rule(*args, clip=clip, amax_target=amax_target)
            finally:
                self.verify = True
            expected = self.reference(*args, clip=clip, amax_target=amax_target)
            assert torch.equal(result, expected), (tuple(x.shape), scaling, alpha, center_mode, group_size)
            self.calls["real_qdq_exact"] += 1
            return result
        if not self.enabled or self.in_segment:
            self.calls["reference_in_segment" if self.in_segment else "reference"] += 1
            return self.reference(*args, clip=clip, amax_target=amax_target)
        width = x.shape[-1] if group_size is None else group_size
        if (format != "hif8" or x.dtype != torch.bfloat16 or x.shape[-1] % width or clip != 1.0
                or not all(isinstance(v, (int, float)) for v in (scaling, alpha, center_mode))):
            self.calls["reference_fallback"] += 1
            return self.reference(*args, clip=clip, amax_target=amax_target)
        stats = formats._last_group_stats(x, width, need_range=False)
        params = [self.scalar(v, x.device, x.shape[0]) for v in (scaling, alpha, center_mode)]
        center, scale = formats._scale_from_rule(stats, *params, format, amax_target)
        if self.generation and width == 128 and x.shape[0] > 16:
            groups = x.numel() // 128
            padded = 1 << (groups - 1).bit_length()
            values = F.pad(x.reshape(groups, 128), (0, 0, 0, padded-groups))
            scales = F.pad(scale.reshape(-1), (0, padded-groups), value=1.0)
            centers = F.pad(center.reshape(-1), (0, padded-groups))
            result = packed.run(values, scales, centers)[:groups]
            normalized = (x.reshape(groups, 128).float()-center.reshape(-1, 1))/scale.reshape(-1, 1)
            result = torch.where(normalized.abs() < 2.0**-23, center.reshape(-1, 1).to(x.dtype), result)
            self.calls["packed_zero_guard"] += 1
            return result.reshape(x.shape)
        if width == x.shape[-1]:
            self.calls["triton_row"] += 1
            return hif8_kernels.row_qdq(x, scale, center)
        self.calls["triton_group"] += 1
        return hif8_kernels.group_qdq(x, scale, center, width)

    @contextmanager
    def execution(self, enabled=True, *, generation=False, audit=None, collect=None):
        old = self.enabled, self.generation
        self.enabled, self.generation = enabled, generation
        with ExitStack() as stack:
            stack.enter_context(grouped.grouped_expert_eval(self.model, "npu", collect=collect,
                                                           quantize_activations=quantize_activations))
            if generation and enabled:
                self.decode = stack.enter_context(layer_graph(self.model))
                original_replay = self.decode.replay

                def replay(*args, **kwargs):
                    previous, self.in_segment = self.in_segment, True
                    try:
                        return original_replay(*args, **kwargs)
                    finally:
                        self.in_segment = previous
                self.decode.replay = replay

            def quantize(x, rule, layer, kind):
                if generation and enabled and x.shape[0] == 8 and x.shape[-2] == 1:
                    return self.decode.replay(("kv", layer, kind), lambda v: kv_quantization.quantize_heads(v, rule), (x,))[0]
                return kv_quantization.quantize_heads(x, rule)

            kv = stack.enter_context(quantized_kv(self.model, self.rules, quantize, audit)) if self.rules else None
            try:
                yield kv
            finally:
                if generation and enabled:
                    self.graph_reports.append(self.decode.report)
                self.enabled, self.generation = old

    def generate(self, lm, original, context, max_length, stop, **kwargs):
        if self.enabled and context.shape[0] == 8:
            key = context.device, torch.npu.current_stream(context.device).npu_stream
            if key not in self.decode.warmed:
                begin = time.monotonic()
                self.decode.frozen = False
                try:
                    original(lm, context, context.shape[1]+3, [], **dict(kwargs, min_new_tokens=3))
                    sync()
                    self.decode.warmed.add(key)
                finally:
                    self.decode.frozen = True
                self.decode.report["warmup_seconds"] += time.monotonic()-begin
        sync()
        begin = time.monotonic()
        output = original(lm, context, max_length, stop, **kwargs)
        sync()
        lm.generation_batches.append({"shape": list(context.shape), "seconds": time.monotonic()-begin,
                                      "steps": output.shape[1]-context.shape[1], "capped": output.shape[1]>=max_length,
                                      "memory": memory()})
        print("GENERATION_BATCH", lm.generation_batches[-1], flush=True)
        gc.collect()
        return output


class ScoringRuntime(Runtime):
    def generate(self, lm, original, context, max_length, stop, **kwargs):
        forwards = []

        def count(*_):
            forwards.append(1)
            if self.decode is not None and len(forwards) >= 8:
                self.decode.verify = False

        handle = self.model.register_forward_hook(count)
        try:
            output = super().generate(lm, original, context, max_length, stop, **kwargs)
        finally:
            handle.remove()
        if self.enabled:
            self.decode.report["warmup_forwards"] += len(forwards) - (output.shape[1] - context.shape[1])
        return output
