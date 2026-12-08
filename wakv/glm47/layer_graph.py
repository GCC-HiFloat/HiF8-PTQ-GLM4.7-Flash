"""GLM47 batch-eight layer-graph execution."""
from collections import Counter
from contextlib import contextmanager
from types import MethodType
from unittest.mock import patch

import torch
from transformers.models.glm4_moe_lite import modeling_glm4_moe_lite as upstream

from hif8_lab.models import kv_cache
from hif8_lab.models.decode_graph import DecodeGraph


def prefix(layer, x, cos, sin):
    attention = layer.self_attn
    hidden = layer.input_layernorm(x)
    batch, length = hidden.shape[:2]
    if attention.q_lora_rank is None:
        query = attention.q_proj(hidden)
    else:
        query = attention.q_b_proj(attention.q_a_layernorm(attention.q_a_proj(hidden)))
    query = query.view(batch, length, -1, attention.qk_head_dim).transpose(1, 2)
    q_pass, q_rot = query.split([attention.qk_nope_head_dim, attention.qk_rope_head_dim], -1)
    compressed = attention.kv_a_proj_with_mqa(hidden)
    k_pass, k_rot = compressed.split([attention.kv_lora_rank, attention.qk_rope_head_dim], -1)
    k_pass = attention.kv_b_proj(attention.kv_a_layernorm(k_pass))
    k_pass = k_pass.view(batch, length, -1, attention.qk_nope_head_dim + attention.v_head_dim).transpose(1, 2)
    k_pass, value = k_pass.split([attention.qk_nope_head_dim, attention.v_head_dim], -1)
    k_rot = k_rot.view(batch, 1, length, attention.qk_rope_head_dim)
    rotary = upstream.apply_rotary_pos_emb_interleave if attention.config.rope_interleave else upstream.apply_rotary_pos_emb
    q_rot, k_rot = rotary(q_rot, k_rot, cos, sin)
    k_rot = k_rot.expand(*k_pass.shape[:-1], -1)
    return hidden, torch.cat((q_pass, q_rot), -1), torch.cat((k_pass, k_rot), -1), value


def tail(layer, residual, attended):
    hidden = residual + layer.self_attn.o_proj(attended)
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


@contextmanager
def layer_graph(model):
    graph = DecodeGraph(model)
    graph.enabled = True
    graph.verify = False
    graph.report.update(mode="glm47_layer_graph", decode_batch_size=8,
                        fallback="prefill, non-batch8, or unwarmed signature stays eager",
                        verified_outputs=Counter())
    saved = []

    def replay(name, fn, tensors, keepalive=()):
        result = graph.replay(name, fn, tensors, keepalive)
        if graph.verify:
            expected = fn(*tensors)
            expected = expected if isinstance(expected, tuple) else (expected,)
            assert all(torch.equal(a, b) for a, b in zip(result, expected, strict=True)), name
            graph.report["verified_outputs"][name[0]] += 1
        return result

    def bind(module, wrapper):
        attr = "_old_forward" if hasattr(module, "_hf_hook") else "forward"
        original = getattr(module, attr)
        saved.append((module, attr, original))
        setattr(module, attr, MethodType(wrapper(original), module))

    def wrap_layer(original):
        def forward(layer, hidden_states, attention_mask=None, position_ids=None,
                    past_key_values=None, use_cache=False, cache_position=None,
                    position_embeddings=None, **kwargs):
            if not graph.enabled or hidden_states.shape[:2] != (8, 1) or torch.is_grad_enabled():
                return original(hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                                past_key_values=past_key_values, use_cache=use_cache,
                                cache_position=cache_position, position_embeddings=position_embeddings, **kwargs)
            cos, sin = position_embeddings
            name = layer.self_attn.layer_idx
            hidden, *qkv = replay(("prefix", name), lambda x, c, s: prefix(layer, x, c, s),
                                  (hidden_states, cos, sin))
            attended, _ = layer.self_attn(hidden_states=hidden, position_embeddings=position_embeddings,
                                          attention_mask=attention_mask, past_key_values=past_key_values,
                                          cache_position=cache_position, position_ids=position_ids,
                                          use_cache=use_cache, _graph_qkv=qkv, **kwargs)
            keepalive = (layer.mlp.experts.forward,) if hasattr(layer.mlp, "experts") else ()
            result, = replay(("tail", name), lambda x, a: tail(layer, x, a),
                              (hidden_states, attended), keepalive)
            return result
        return forward

    def wrap_attention(original):
        def forward(module, hidden_states, position_embeddings, attention_mask,
                    past_key_values=None, cache_position=None, _graph_qkv=None, **kwargs):
            if _graph_qkv is None:
                return original(hidden_states, position_embeddings=position_embeddings,
                                attention_mask=attention_mask, past_key_values=past_key_values,
                                cache_position=cache_position, **kwargs)
            query, key, value = _graph_qkv
            if past_key_values is not None:
                cos, sin = position_embeddings
                key, value = past_key_values.update(key, value, module.layer_idx,
                    {"sin": sin, "cos": cos, "cache_position": cache_position})
            output, weights = upstream.eager_attention_forward(
                module, query, key, value, attention_mask, dropout=0.0, scaling=module.scaling, **kwargs)
            return output.reshape(*hidden_states.shape[:-1], -1).contiguous(), weights
        return forward

    original_kv = kv_cache.quantize_token_heads

    def quantize(x, format, scaling, std_multiplier, group_size=None):
        if not graph.enabled or x.shape[0] != 8 or x.shape[-2] != 1 or torch.is_grad_enabled():
            return original_kv(x, format, scaling, std_multiplier, group_size)
        result, = replay(("kv", format, scaling, std_multiplier, group_size),
                         lambda value: original_kv(value, format, scaling, std_multiplier, group_size), (x,))
        return result

    try:
        layers = [module for module in model.modules() if isinstance(module, upstream.Glm4MoeLiteDecoderLayer)]
        assert len(layers) == 47
        for layer in layers:
            bind(layer, wrap_layer)
            bind(layer.self_attn, wrap_attention)
        with patch.object(kv_cache, "quantize_token_heads", quantize):
            yield graph
    finally:
        for module, attr, original in reversed(saved):
            setattr(module, attr, original)
        for device in {key[1] for key in graph.entries}:
            torch.npu.synchronize(device)
        for key, entry in graph.entries.items():
            with torch.npu.device(key[1]):
                entry[2].reset()
        graph.entries.clear()
