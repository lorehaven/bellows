# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers>=5", "safetensors", "huggingface_hub"]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""A tiny random model of a real model's architecture, with HF transformers' logits for it.

    uv run scripts/tiny_model.py <hf-id or config.json> <name> [--out DIR]

Takes the real config (a Hub id, or a local config.json), keeps every architectural choice
(family, layer pattern, rotary details, gates, experts, ...) and shrinks the sizes to what
bellows' kernels take (DeltaNet heads stay 128 wide, top-k at most 16). For a multimodal
config only the language model is built. The weights are random (seed 0), rounded to bf16 and
saved with `save_pretrained` (so in transformers' own storage layout, e.g. fused experts) to
DIR/<name> (default ~/.cache/bellows/tiny/<name>). The model then runs in f32 on fixed tokens
and the last token's logits go to crates/bellows-model/tests/data/tiny/<name>.json, which
`tests/families.rs` checks bellows against (CPU reference and GPU).
"""

import argparse
import json
import math
import os
import pathlib
import sys

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

REPO = pathlib.Path(__file__).resolve().parent.parent
TOKENS = 24
VOCAB = 512
# Smallest gap between the k-th and (k+1)-th router logit of any token in any layer. Random
# routers have near-ties; the GPU's prefill GEMM rounds its inputs to f16 (about 5e-3 here), so a
# closer choice can flip and the comparison would test the tie, not the model. Token sets are
# drawn until every choice is clear.
ROUTER_MARGIN = 2e-2

# Sizes of the shrunk model. Keys absent from the real config are not added.
SHRINK = {
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "vocab_size": VOCAB,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "num_experts": 8,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64,
}


def load_config(source):
    path = pathlib.Path(source)
    if path.is_file():
        return transformers.PretrainedConfig.from_json_file(str(path)).to_dict()
    if path.is_dir():
        return json.loads((path / "config.json").read_text())
    from huggingface_hub import hf_hub_download

    return json.loads(pathlib.Path(hf_hub_download(source, "config.json")).read_text())


def shrink(cfg):
    """The language model's config with small sizes and the same architecture."""
    text = dict(cfg.get("text_config") or cfg)
    if "text_config" in cfg and "model_type" not in text:
        text["model_type"] = cfg["model_type"] + "_text"
    for k, v in SHRINK.items():
        if k in text:
            text[k] = v
    if "head_dim" not in text:
        text["head_dim"] = SHRINK["head_dim"]
    # Keep the layer pattern: one period of it (4 layers of a 3:1 hybrid), at least 2 layers.
    kinds = text.get("layer_types")
    interval = text.get("full_attention_interval")
    layers = interval if interval else (4 if kinds and len(set(kinds)) > 1 else 2)
    if kinds:
        period = kinds.index("full_attention") + 1 if "full_attention" in kinds else 1
        layers = max(2, period)
        text["layer_types"] = kinds[:layers]
    text["num_hidden_layers"] = layers
    if "mlp_only_layers" in text:
        text["mlp_only_layers"] = [l for l in text["mlp_only_layers"] if l < layers]
    if "num_experts_per_tok" in text:
        text["num_experts_per_tok"] = min(text["num_experts_per_tok"], 2)
    # Interleaved multimodal rotary sections: rescaled to the smaller rotary width.
    rope = text.get("rope_parameters") or {}
    if "mrope_section" in rope:
        pairs = int(text["head_dim"] * rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0))) // 2
        total = sum(rope["mrope_section"])
        sec = [s * pairs // total for s in rope["mrope_section"]]
        sec[0] += pairs - sum(sec)
        rope["mrope_section"] = sec
    for k in ("sliding_window",):
        if text.get(k):
            text[k] = 4096
    text.pop("quantization_config", None)
    for k in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if k in text:
            text[k] = 0
    text["tie_word_embeddings"] = cfg.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
    return text


def randomize(model):
    """Weights with O(1) activations: matrices ~ N(0, 1/fan_in), vectors their init + noise."""
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                fan_in = p.shape[-1]
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(fan_in))
            else:
                p.add_(0.1 * torch.randn(p.shape, generator=g))
            # Stored in bf16: the reference runs on the rounded values.
            p.copy_(p.to(torch.bfloat16).to(torch.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("name")
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/bellows/tiny"))
    a = ap.parse_args()
    real = load_config(a.source)
    text = shrink(real)
    config = AutoConfig.for_model(**text)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    randomize(model)
    model.eval()
    out = pathlib.Path(a.out) / a.name
    model.to(torch.bfloat16).save_pretrained(out)
    # The logits of the files as saved, loaded fresh in f32 (a model cast to bf16 and back
    # would also have rounded its rotary frequencies).
    model = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    gaps = []
    k = getattr(model.config, "num_experts_per_tok", 0)

    def router_gap(module, inputs, output):
        x = inputs[0].reshape(-1, inputs[0].shape[-1])
        top = torch.sort(x @ module.weight.T, dim=-1, descending=True).values
        gaps.append(float((top[:, k - 1] - top[:, k]).min()))

    for name, module in model.named_modules():
        if k and name.endswith("mlp.gate") and getattr(module, "weight", None) is not None:
            module.register_forward_hook(router_gap)
    for seed in range(1, 1000):
        g = torch.Generator().manual_seed(seed)
        tokens = torch.randint(1, VOCAB, (1, TOKENS), generator=g)
        gaps.clear()
        with torch.no_grad():
            logits = model(tokens).logits[0, -1].tolist()
        if not gaps or min(gaps) >= ROUTER_MARGIN:
            break
    else:
        sys.exit(f"no token set with router margins of {ROUTER_MARGIN} in 1000 tries")
    if gaps:
        print(f"token seed {seed}: smallest router margin {min(gaps):.3g}", file=sys.stderr)
    data = {
        "name": a.name,
        "source": a.source,
        "model_type": config.model_type,
        "architecture": type(model).__name__,
        "transformers": transformers.__version__,
        "dir": str(out),
        "tokens": tokens[0].tolist(),
        "logits_last": [round(x, 6) for x in logits],
    }
    dest = REPO / "crates/bellows-model/tests/data/tiny" / f"{a.name}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data) + "\n")
    print(f"{out}\n{dest}: {config.model_type}, {text['num_hidden_layers']} layers, argmax {max(range(len(logits)), key=logits.__getitem__)}", file=sys.stderr)


if __name__ == "__main__":
    main()
