"""Convert one of our OLMo-format checkpoints (step*-unsharded/{model.pt,config.yaml}) to a Hugging Face folder.

    python lift_hf/convert_to_hf.py --ckpt <step dir> --out <dir> --kind plain|lift [--top-k 1024 --temperature 1.5]

* plain: a Transformer / Distillation model / teacher -> `Olmo2ForCausalLM`, loadable with plain transformers.
* lift:  a LIFT model -> `LiftForCausalLM` (our `lift_hf` code, shipped in the folder; trust_remote_code=True).

The weight mapping is the one of transformers' own OLMo 2 converter (convert_olmo2_to_hf.py in the OLMo repository):
fused att_proj -> q/k/v, fused ff_proj -> up/gate, attn_norm/ff_norm -> post_attention/post_feedforward norms.
Every source tensor must be consumed and every target tensor filled (strict), or the script fails.
Weights are written as float32 safetensors, the precision they were trained and checkpointed in. The
tokenizer is the official dolma2 tokenizer of allenai/OLMo-2-0425-1B. Writes provenance.json.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
import yaml
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
# Every model in the paper uses the dolma2 tokenizer of OLMo 2.
TOKENIZER_REPO = "allenai/OLMo-2-0425-1B"
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
]


def map_weights(sd: dict, n_layers: int, d: int, n_heads: int, n_kv: int, kind: str) -> dict:
    head = d // n_heads
    out, used = {}, set()

    def take(k):
        used.add(k)
        return sd[k]

    for i in range(n_layers):
        p = f"transformer.blocks.{i}."
        q, k, v = torch.split(take(p + "att_proj.weight"), [d, head * n_kv, head * n_kv], dim=0)
        up, gate = torch.chunk(take(p + "ff_proj.weight"), 2, dim=0)
        h = f"model.layers.{i}."
        out.update(
            {
                h + "self_attn.q_proj.weight": q,
                h + "self_attn.k_proj.weight": k,
                h + "self_attn.v_proj.weight": v,
                h + "self_attn.o_proj.weight": take(p + "attn_out.weight"),
                h + "self_attn.q_norm.weight": take(p + "q_norm.weight"),
                h + "self_attn.k_norm.weight": take(p + "k_norm.weight"),
                h + "mlp.gate_proj.weight": gate,
                h + "mlp.up_proj.weight": up,
                h + "mlp.down_proj.weight": take(p + "ff_out.weight"),
                h + "post_attention_layernorm.weight": take(p + "attn_norm.weight"),
                h + "post_feedforward_layernorm.weight": take(p + "ff_norm.weight"),
            }
        )
    out["model.embed_tokens.weight"] = take("transformer.wte.weight")
    out["model.norm.weight"] = take("transformer.ln_f.weight")
    out["lm_head.weight"] = (
        take("transformer.ff_out.weight") if "transformer.ff_out.weight" in sd else sd["transformer.wte.weight"]
    )
    if kind == "lift":
        for k in (
            "init_state",
            "dummy_state",
            "state_fusion.sv_proj.weight",
            "state_fusion.gate_up_proj.weight",
            "state_fusion.down_proj.weight",
        ):
            out[k] = take(k)
    left = set(sd) - used
    if left:
        raise SystemExit(f"unconsumed source tensors ({len(left)}): {sorted(left)[:8]}")
    return out


def hf_config_kwargs(m: dict) -> dict:
    for flag in ("attention_layer_norm", "norm_after", "rope"):
        if not m.get(flag):
            raise SystemExit(f"not an OLMo 2 checkpoint: model.{flag} is {m.get(flag)!r}")
    if m.get("activation_type") != "swiglu" or m.get("layer_norm_type") != "rms" or m.get("scale_logits"):
        raise SystemExit("unexpected activation / norm / logit scaling for OLMo 2")
    d, n_heads = m["d_model"], m["n_heads"]
    inter = m["mlp_hidden_size"] // 2 if m.get("mlp_hidden_size") else d * m["mlp_ratio"] // 2
    return dict(
        vocab_size=m["embedding_size"],
        hidden_size=d,
        intermediate_size=inter,
        num_hidden_layers=m["n_layers"],
        num_attention_heads=n_heads,
        num_key_value_heads=m.get("n_kv_heads") or n_heads,
        max_position_embeddings=m["max_sequence_length"],
        rms_norm_eps=m["layer_norm_eps"],
        tie_word_embeddings=bool(m["weight_tying"]),
        pad_token_id=m["pad_token_id"],
        eos_token_id=m["eos_token_id"],
        bos_token_id=None,
        rope_parameters={"rope_type": "default", "rope_theta": float(m["rope_theta"])},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--kind", required=True, choices=["plain", "lift"])
    ap.add_argument("--top-k", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.5)
    ap.add_argument("--provenance", default="{}", help="JSON merged into provenance.json (run, step, tokens, ...)")
    a = ap.parse_args()

    m = yaml.safe_load((a.ckpt / "config.yaml").read_text())["model"]
    kw = hf_config_kwargs(m)
    sd = torch.load(a.ckpt / "model.pt", map_location="cpu", weights_only=True)
    if any(sd[k].dtype != torch.float32 for k in sd):
        raise SystemExit("expected float32 checkpoint tensors")
    weights = map_weights(sd, m["n_layers"], m["d_model"], m["n_heads"], kw["num_key_value_heads"], a.kind)

    if a.kind == "lift":
        from lift_hf.configuration_lift import LiftConfig
        from lift_hf.modeling_lift import LiftForCausalLM

        LiftConfig.register_for_auto_class()
        LiftForCausalLM.register_for_auto_class("AutoModelForCausalLM")
        cfg = LiftConfig(lift_top_k=a.top_k, lift_temperature=a.temperature, lift_mode="self", **kw)
        model = LiftForCausalLM(cfg)
    else:
        from transformers import Olmo2Config, Olmo2ForCausalLM

        cfg = Olmo2Config(**kw)
        model = Olmo2ForCausalLM(cfg)
    model = model.float()
    missing, unexpected = model.load_state_dict(weights, strict=False)
    missing = [k for k in missing if not (cfg.tie_word_embeddings and k == "lm_head.weight")]
    if missing or unexpected:
        raise SystemExit(f"state dict mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
    if cfg.tie_word_embeddings and model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise SystemExit("tie_word_embeddings is set but lm_head is not tied to embed_tokens")

    a.out.mkdir(parents=True, exist_ok=True)
    model.config.architectures = [type(model).__name__]
    model.generation_config.eos_token_id = m["eos_token_id"]
    model.generation_config.pad_token_id = m["pad_token_id"]
    model.generation_config.bos_token_id = None
    model.save_pretrained(a.out, safe_serialization=True, max_shard_size="5GB")
    for f in TOKENIZER_FILES:
        shutil.copy2(hf_hub_download(TOKENIZER_REPO, f), a.out / f)

    if a.kind == "lift":
        # model_type "lift" is unknown to AutoTokenizer, which then falls back to tokenizer_config.json's
        # class. The OLMo 2 file names GPT2Tokenizer, which in transformers >= 5 pre-tokenizes differently
        # from tokenizer.json. PreTrainedTokenizerFast loads tokenizer.json as-is in every version.
        tc_path = a.out / "tokenizer_config.json"
        tc = json.loads(tc_path.read_text())
        tc["tokenizer_class"] = "PreTrainedTokenizerFast"
        tc_path.write_text(json.dumps(tc, indent=2) + "\n")

    # transformers < 5 reads `rope_theta`, >= 5 reads `rope_parameters`: write both so neither falls back
    # silently to its default theta of 10,000.
    cj = json.loads((a.out / "config.json").read_text())
    cj["rope_theta"] = float(m["rope_theta"])
    cj["rope_parameters"] = {"rope_type": "default", "rope_theta": float(m["rope_theta"])}
    (a.out / "config.json").write_text(json.dumps(cj, indent=2, sort_keys=True) + "\n")

    st = a.ckpt / "model.pt"
    prov = dict(
        source_checkpoint=str(a.ckpt),
        source_model_pt_bytes=st.stat().st_size,
        source_model_pt_sha256_first_64MiB=hashlib.sha256(st.open("rb").read(64 << 20)).hexdigest(),
        kind=a.kind,
        lift_top_k=a.top_k if a.kind == "lift" else None,
        lift_temperature=a.temperature if a.kind == "lift" else None,
        n_params=sum(p.numel() for p in model.parameters()),
    )
    prov.update(json.loads(a.provenance))
    (a.out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"wrote {a.out}: {type(model).__name__}, {prov['n_params'] / 1e6:.1f}M params")


if __name__ == "__main__":
    main()
