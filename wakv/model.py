"""Model placement and logical projection coverage for GLM-4.7-Flash."""
import json
from pathlib import Path

import torch
import torch_npu  # Register the NPU device backend.
from safetensors import safe_open

from hif8_lab.models.loading import load_model
from hif8_lab.quantization.linear import inspect_coverage


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
GLM47_LAYERS = 47
KV_LAYERS = {"glm47": tuple(range(GLM47_LAYERS))}
LINEARS = {"glm47": 6264}
MODELS = {"glm47": "zai-org/GLM-4.7-Flash"}
WIKITEXT = Path("datasets/Salesforce__wikitext")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    temp.replace(path)


def sync():
    for device in range(torch.npu.device_count()):
        torch.npu.synchronize(device)


def memory():
    return {str(d): {"allocated": torch.npu.memory_allocated(d), "reserved": torch.npu.memory_reserved(d),
                     "peak_allocated": torch.npu.max_memory_allocated(d)} for d in range(torch.npu.device_count())}


def prepare_model(family, path):
    expected_linears = LINEARS[family]
    cards = 2
    if torch.npu.device_count() != cards:
        raise RuntimeError(f"Expose exactly {cards} reserved NPUs for {family} with ASCEND_RT_VISIBLE_DEVICES")
    config = dict(path=str(path.resolve()), dtype="bfloat16", device="npu:0",
                  device_map="balanced", attention="eager", linearize_experts=True,
                  max_memory={str(i): "52GiB" for i in range(cards)})
    model, tokenizer = load_model(config)
    coverage = inspect_coverage(model)
    if len(coverage["linear_weights"]) != expected_linears or coverage["unsupported"]:
        raise ValueError(f"Unexpected Linear coverage for {family}: {len(coverage['linear_weights'])}")
    from hif8_lab.models.experts import LinearExperts
    from hif8_lab.models.grouped import GroupedExperts

    for name, module in model.named_modules():
        if isinstance(module, LinearExperts):
            GroupedExperts(module, [module.gate_up, module.down], module.act_fn, "npu", name)
    return model, tokenizer, coverage


def weight_catalog(family, path):
    mapping = read(path / "model.safetensors.index.json")["weight_map"]
    result = {}
    for key, shard in sorted(mapping.items()):
        if not key.startswith("model.layers.") or not key.endswith(".weight"):
            continue
        name = key.removesuffix(".weight")
        keys = [key]
        if int(key.split(".")[2]) >= GLM47_LAYERS or ".mlp.gate.weight" in key or "layernorm" in key:
            continue
        if ".mlp.experts." in name:
            prefix, expert, projection = name.rsplit(".", 2)
            if projection == "up_proj":
                continue
            name = f"{prefix}.{'gate_up' if projection == 'gate_proj' else 'down'}.{expert}"
            if projection == "gate_proj":
                keys.append(key.replace(".gate_proj.weight", ".up_proj.weight"))
        result[name] = [(k, mapping[k]) for k in keys]
    assert len(result) == LINEARS[family], (family, len(result))
    return result


def read_weight(path, sources):
    parts = []
    for name, shard in sources:
        with safe_open(path / shard, framework="pt", device="cpu") as handle:
            parts.append(handle.get_tensor(name))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
