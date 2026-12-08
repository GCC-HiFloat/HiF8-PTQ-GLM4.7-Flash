"""Capture and replay NPU decode segments by input signature."""
from collections import Counter
import time

import torch


class DecodeGraph:
    def __init__(self, model):
        self.model = model
        self.entries = {}
        self.warmed = set()
        self.frozen = True
        self.report = {"mode": "packed_fused_graph", "decode_batch_size": 16,
                       "calls": Counter(), "cold_seconds": 0.0, "warmup_seconds": 0.0,
                       "warmup_forwards": 0, "scope": "model_device_stream_signature",
                       "fallback": "prefill, non-batch16, or unwarmed signature stays eager"}

    def replay(self, name, fn, tensors, keepalive=()):
        device = tensors[0].device
        with torch.npu.device(device):
            current = torch.npu.current_stream(device)
            key = (name, device, current.npu_stream,
                   tuple((tuple(x.shape), tuple(x.stride()), x.dtype) for x in tensors))
            if key not in self.entries:
                if self.frozen:
                    self.report["calls"]["unwarmed_fallback"] += 1
                    result = fn(*tensors)
                    return result if isinstance(result, tuple) else (result,)
                begin = time.perf_counter()
                with torch.inference_mode(False), torch.no_grad():
                    static = tuple(x.clone() for x in tensors)
                    stream = torch.npu.Stream(device=device)
                    stream.wait_stream(current)
                    with torch.npu.stream(stream):
                        for _ in range(2):
                            fn(*static)
                    stream.synchronize()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        result = fn(*static)
                outputs = result if isinstance(result, tuple) else (result,)
                self.entries[key] = static, outputs, graph, stream, tuple(keepalive)
                self.report["calls"]["captures"] += 1
                self.report["cold_seconds"] += time.perf_counter() - begin
            static, outputs, graph, _, _ = self.entries[key]
            for dst, src in zip(static, tensors, strict=True):
                dst.copy_(src)
            graph.replay()
            self.report["calls"]["kv_replays" if name[0] == "kv" else "segment_replays"] += 1
            return tuple(y.clone() for y in outputs)
