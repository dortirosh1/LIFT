"""Load a Hugging Face-format OLMo 2 or LIFT folder into the native modules.

`lift_hf/convert_to_hf.py` exports native checkpoints as `Olmo2ForCausalLM` (Transformers) and
`LiftForCausalLM` (LIFT) folders: `config.json` plus float32 safetensors. This module is its inverse.
It rebuilds the native `ModelConfig` from `config.json` and the native state dict from the HF tensors
(q/k/v -> fused `att_proj`, up/gate -> fused `ff_proj`, post-attention / post-feedforward norms ->
`attn_norm` / `ff_norm`), then loads strictly into `OLMo` or `StateVectorOLMo`. The weights are
float32 on both sides, so the mapping is lossless: a folder computes exactly what the native
checkpoint it was exported from computes.

    model = load_olmo2_hf_as_native("/path/to/hf-folder", device="cuda", dtype=torch.bfloat16)
    model = load_lift_hf_as_native("/path/to/lift-folder", device="cuda")
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch

from .config import ModelConfig
from .model import OLMo

log = logging.getLogger(__name__)

__all__ = [
    "LIFT_STATE_CONFIG",
    "PAPER_TOP_K",
    "PAPER_TEMPERATURE",
    "lift_state_config",
    "hf_to_native_state_dict",
    "model_config_from_hf",
    "read_hf_folder",
    "load_olmo2_hf_as_native",
    "load_lift_hf_as_native",
]

# The real tokens of the dolma2 tokenizer; config.json's vocab_size is the padded embedding size.
DOLMA2_VOCAB_SIZE = 100278

# The input channel of every LIFT model in the paper: the fed-back state is the probability-weighted
# sum of input-embedding rows over the top-k tokens of the previous position's distribution at
# temperature T, fused into the token embedding by a SwiGLU layer, with a learned dummy state for the
# positions that receive no state. These are the StateVectorConfig fields that change the forward pass;
# k and T are set per model.
LIFT_STATE_CONFIG: Dict[str, Any] = dict(
    state_source="teacher_probs",
    vsv_embedding_mode="wte",
    vsv_embed_scatter_matmul=True,
    vsv_topk_select_bf16=True,
    swiglu_fusion=True,
    vsv_dummy_enable=True,
    vsv_dummy_mode="vector",
)
PAPER_TOP_K, PAPER_TEMPERATURE = 1024, 1.5


def lift_state_config(top_k: int = PAPER_TOP_K, temperature: float = PAPER_TEMPERATURE):
    """The StateVectorConfig of a released LIFT model with `top_k` fed-back tokens at `temperature`."""
    from .state_vector_model import StateVectorConfig

    return StateVectorConfig(
        teacher_model_name="",
        teacher_revision="",
        vsv_top_k=int(top_k),
        vsv_temperature=float(temperature),
        **LIFT_STATE_CONFIG,
    )


def hf_to_native_state_dict(sd: Dict[str, torch.Tensor], n_layers: int, tied: bool) -> Dict[str, torch.Tensor]:
    """Map HF OLMo 2 / LIFT tensor names to native ones. Strict: every HF tensor must be consumed."""
    out, used = {}, set()

    def take(k):
        used.add(k)
        return sd[k]

    for i in range(n_layers):
        h, p = f"model.layers.{i}.", f"transformer.blocks.{i}."
        a = h + "self_attn."
        out[p + "att_proj.weight"] = torch.cat(
            [take(a + "q_proj.weight"), take(a + "k_proj.weight"), take(a + "v_proj.weight")], dim=0
        )
        out[p + "attn_out.weight"] = take(a + "o_proj.weight")
        out[p + "q_norm.weight"] = take(a + "q_norm.weight")
        out[p + "k_norm.weight"] = take(a + "k_norm.weight")
        # native ff_proj stacks [up; gate], the order OLMo's SwiGLU chunks it in
        out[p + "ff_proj.weight"] = torch.cat(
            [take(h + "mlp.up_proj.weight"), take(h + "mlp.gate_proj.weight")], 0
        )
        out[p + "ff_out.weight"] = take(h + "mlp.down_proj.weight")
        out[p + "attn_norm.weight"] = take(h + "post_attention_layernorm.weight")
        out[p + "ff_norm.weight"] = take(h + "post_feedforward_layernorm.weight")
    out["transformer.wte.weight"] = take("model.embed_tokens.weight")
    out["transformer.ln_f.weight"] = take("model.norm.weight")
    if "lm_head.weight" in sd:
        head = take("lm_head.weight")
        if not tied:
            out["transformer.ff_out.weight"] = head
    for k in ("init_state", "dummy_state"):
        if k in sd:
            out[k] = take(k)
    for k in [k for k in sd if k.startswith("state_fusion.")]:
        out[k] = take(k)
    left = set(sd) - used
    if left:
        raise ValueError(f"unmapped HF tensors ({len(left)}): {sorted(left)[:8]}")
    return out


def _flash_attention_available() -> bool:
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


def model_config_from_hf(cj: Dict[str, Any], flash_attention: Optional[bool] = None) -> ModelConfig:
    """The native ModelConfig of an OLMo 2 / LIFT `config.json`.

    Flash attention is a kernel choice, not part of the weights. By default it follows the paper's
    configs: on for d_model > 1024 (the 350M and 1B models), off for the 135M ones, and off with a
    warning when flash-attn is not installed (SDPA then differs from the paper in the last bf16 digits).
    """
    d, nh = cj["hidden_size"], cj["num_attention_heads"]
    theta = float(cj.get("rope_theta") or cj["rope_parameters"]["rope_theta"])
    if flash_attention is None:
        flash_attention = d > 1024
        if flash_attention and not _flash_attention_available():
            log.warning("flash-attn is not available: using SDPA instead of the paper's flash attention")
            flash_attention = False
    return ModelConfig(
        d_model=d,
        n_heads=nh,
        n_kv_heads=None if cj.get("num_key_value_heads", nh) == nh else cj["num_key_value_heads"],
        n_layers=cj["num_hidden_layers"],
        mlp_ratio=8,
        mlp_hidden_size=None if cj["intermediate_size"] == 4 * d else 2 * cj["intermediate_size"],
        activation_type="swiglu",
        block_type="sequential",
        rope=True,
        rope_full_precision=True,
        rope_theta=int(theta) if theta.is_integer() else theta,
        flash_attention=flash_attention,
        attention_layer_norm=True,
        layer_norm_type="rms",
        layer_norm_with_affine=True,
        layer_norm_eps=cj["rms_norm_eps"],
        attention_layer_norm_with_affine=True,
        max_sequence_length=cj["max_position_embeddings"],
        include_bias=False,
        bias_for_layer_norm=False,
        scale_logits=False,
        vocab_size=DOLMA2_VOCAB_SIZE,
        embedding_size=cj["vocab_size"],
        weight_tying=bool(cj["tie_word_embeddings"]),
        eos_token_id=cj["eos_token_id"],
        pad_token_id=cj["pad_token_id"],
        init_device="cpu",
        norm_after=True,
    )


def read_hf_folder(
    hf_dir: Union[str, Path], flash_attention: Optional[bool] = None
) -> Tuple[Dict[str, Any], ModelConfig, Dict[str, torch.Tensor]]:
    """(config.json, native ModelConfig, native state dict) of an HF-format folder, on the CPU."""
    from safetensors.torch import load_file

    hf_dir = Path(hf_dir)
    cj = json.loads((hf_dir / "config.json").read_text())
    mcfg = model_config_from_hf(cj, flash_attention)
    hf_sd: Dict[str, torch.Tensor] = {}
    for shard in sorted(hf_dir.glob("*.safetensors")):
        hf_sd.update(load_file(str(shard)))
    if not hf_sd:
        raise FileNotFoundError(f"no safetensors in {hf_dir}")
    return cj, mcfg, hf_to_native_state_dict(hf_sd, mcfg.n_layers, mcfg.weight_tying)


def _place(model: torch.nn.Module, mcfg: ModelConfig, device, dtype: Optional[torch.dtype]) -> torch.nn.Module:
    # flash attention runs only in half precision
    if dtype is None and mcfg.flash_attention:
        dtype = torch.bfloat16
    model = model.to(device=device, dtype=dtype) if dtype is not None else model.to(device)
    return model.eval()


def load_olmo2_hf_as_native(
    hf_dir: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    dtype: Optional[torch.dtype] = None,
    flash_attention: Optional[bool] = None,
) -> OLMo:
    """An `Olmo2ForCausalLM` folder as a native `OLMo`. dtype=None keeps float32 (bf16 under flash)."""
    _, mcfg, sd = read_hf_folder(hf_dir, flash_attention)
    if "state_fusion.sv_proj.weight" in sd:
        raise ValueError(f"{hf_dir} is a LIFT model; use load_lift_hf_as_native")
    model = OLMo(mcfg, init_params=False)
    model.load_state_dict(sd, strict=True)
    return _place(model, mcfg, device, dtype)


def load_lift_hf_as_native(
    hf_dir: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    dtype: Optional[torch.dtype] = None,
    top_k: Optional[int] = None,
    temperature: Optional[float] = None,
    flash_attention: Optional[bool] = None,
):
    """A `LiftForCausalLM` folder as a native `StateVectorOLMo`.

    k and T default to config.json's `lift_top_k` / `lift_temperature`. dtype=None keeps float32
    (bf16 under flash attention).
    """
    from .state_vector_model import StateVectorOLMo

    cj, mcfg, sd = read_hf_folder(hf_dir, flash_attention)
    if "state_fusion.sv_proj.weight" not in sd:
        raise ValueError(f"{hf_dir} is not a LIFT model; use load_olmo2_hf_as_native")
    sc = lift_state_config(
        top_k or cj.get("lift_top_k") or PAPER_TOP_K,
        temperature or cj.get("lift_temperature") or PAPER_TEMPERATURE,
    )
    model = StateVectorOLMo(mcfg, sc, init_params=True)
    model.load_state_dict(sd, strict=True)
    return _place(model, mcfg, device, dtype)
