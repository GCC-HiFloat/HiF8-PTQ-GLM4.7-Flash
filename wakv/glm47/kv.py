"""Per-token/head GLM47 K/V QDQ before attention and real-cache writes."""
from contextlib import contextmanager
from types import MethodType

from ..model import GLM47_LAYERS as LAYERS
from ..kv_quantization import quantize_heads


@contextmanager
def quantized_kv(model, rules, quantizer=None, audit=None):
    layers = [layer.self_attn for layer in model.model.layers]
    assert len(layers) == LAYERS and set(rules) == set(range(LAYERS))
    assert all(layer.qk_head_dim == layer.v_head_dim == 256 for layer in layers)
    report = {"proxy_calls": [0] * LAYERS, "cached_calls": [0] * LAYERS,
              "new_tokens": [0] * LAYERS, "q_quantized": False, "p_quantized": False, "head_dim": 256}
    originals, policy = {layer: layer.forward for layer in layers}, object()

    class Writer:
        def __init__(self, cache):
            self.cache = cache
            if cache is not None and getattr(cache, "_glm47_kv_policy", None) is not policy:
                if cache.get_seq_length() != 0:
                    raise ValueError("K/V quantization requires a fresh cache under this policy")
                cache._glm47_kv_policy = policy

        def update(self, key, value, layer_idx, cache_kwargs=None):
            pair = rules[layer_idx]
            qk, qv = (quantize_heads(key, pair["k"]), quantize_heads(value, pair["v"])) if quantizer is None else (
                quantizer(key, pair["k"], layer_idx, "k"), quantizer(value, pair["v"], layer_idx, "v"))
            report["proxy_calls" if self.cache is None else "cached_calls"][layer_idx] += 1
            report["new_tokens"][layer_idx] += key.shape[0] * key.shape[-2]
            result = (qk, qv) if self.cache is None else self.cache.update(qk, qv, layer_idx, cache_kwargs)
            if audit is not None:
                audit(layer_idx, key, value, qk, qv, result, self.cache is not None)
            return result

    def forward(module, hidden_states, position_embeddings=None, attention_mask=None,
                past_key_values=None, cache_position=None, **kwargs):
        return originals[module](hidden_states, position_embeddings=position_embeddings,
                                 attention_mask=attention_mask, past_key_values=Writer(past_key_values),
                                 cache_position=cache_position, **kwargs)

    try:
        for layer in layers:
            layer.forward = MethodType(forward, layer)
        yield report
    finally:
        for layer, original in originals.items():
            layer.forward = original
