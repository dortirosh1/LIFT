"""Load a LIFT or Transformer model for evaluation, from a native checkpoint or from the Hugging Face Hub.

    from evaluation.load import load_model, load_teacher
    m = load_model("dorti/LIFT-135M")                                         # a Hub repo
    m = load_model("dorti/LIFT-paper-models/135M/teacher-350M-38.4B")         # a Hub subfolder
    m = load_model("dorti/LIFT-paper-models:135M/teacher-350M-38.4B")         # the same
    m = load_model("dorti/LIFT-baselines/135M/transformer-token-matched/seed6198")
    m = load_model("/path/to/stepN")                                          # model.pt + config.yaml
    m = load_model("/path/to/hf-folder")                                      # config.json + *.safetensors

Every spec is loaded into the native modules the paper was evaluated with: `StateVectorOLMo` for a
LIFT model and `OLMo` for a Transformer. A Hugging Face-format folder goes through `olmo.hf_import`, the
lossless inverse of `lift_hf/convert_to_hf.py`, so a Hub model scores exactly like the checkpoint it
was exported from.

LIFT state config. Every released LIFT model uses the same input channel
(`olmo.hf_import.LIFT_STATE_CONFIG`) apart from k, the number of fed-back tokens, and the temperature.
These come from the folder's `config.json`, or for a native checkpoint from its `provenance.json` /
`launch_flags.txt` when present (default: the paper's 1024 and 1.5); `top_k` / `temperature`
override them. A native checkpoint's `config.yaml` is read for its `model` section only, so data paths
elsewhere in it (`${oc.env:LIFT_DATA}/...`) are never resolved.

Teacher and codebook, needed only for teacher-fed evaluation (`load_teacher`), come from the model's
provenance and can be overridden; see `resolve_teacher` and `resolve_codebook`.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]

# The dolma2 tokenizer every released model uses, as an HF tokenizer (for OLMES on native checkpoints).
DEFAULT_HF_TOKENIZER = os.environ.get("LIFT_HF_TOKENIZER", "allenai/OLMo-2-0425-1B")
CODEBOOK_LEVELS = 256  # the paper's teacher codebooks are 8-bit

# The released teachers, by the checkpoint directory older provenance files name them with. Newer
# provenance names the Hub folder directly.
TEACHER_REPO = "dorti/LIFT-baselines"
TEACHERS_ON_HUB = {
    "ladder-135m-cd27b/step27778-unsharded": "teachers/135M-29.6B",
    "vanilla135m-c13b/step6300-unsharded": "teachers/135M-6.7B",
    "vanilla135m-c13b/step12604-unsharded": "135M/transformer-token-matched/seed6198",
    "ladder-350m-cd35b/step36667-unsharded": "teachers/350M-38.4B",
    "ladder-350m-cd70b/step74174-unsharded": "teachers/350M-77.8B",
    "ladder-1b-cd100b/step53333-unsharded": "teachers/1B-111.8B",
    "ladder-1b-cd200b/step105963-unsharded": "teachers/1B-222.2B",
}


@dataclass
class TeacherSpec:
    """A teacher: a local dir (native or HF format), a public HF model at a revision, or a Hub spec."""

    kind: str  # "local" | "hf" | "hub"
    name: str
    revision: str = ""


@dataclass
class Loaded:
    model: torch.nn.Module
    kind: str  # "lift" | "plain"
    tokenizer: Any  # olmo.tokenizer.Tokenizer
    train_ctx: int  # the trained context length
    source: str
    folder: Path  # the local directory the weights came from
    state_config: Any = None  # StateVectorConfig of a LIFT model
    provenance: Dict[str, Any] = field(default_factory=dict)
    hf_tokenizer: str = DEFAULT_HF_TOKENIZER  # what OLMES loads as a fast HF tokenizer
    teacher: Optional[TeacherSpec] = None
    codebook: Optional[Tuple[str, int]] = None  # set by load_teacher: (path, levels), or None
    codebook_override: Optional[str] = None


# ------------------------------------------------------------------------------------------- specs
def parse_hub_spec(spec: str) -> Tuple[str, str]:
    """'org/repo', 'org/repo/sub/dir' or 'org/repo:sub/dir' -> (repo_id, subfolder)."""
    if ":" in spec:
        repo, sub = spec.split(":", 1)
        return repo, sub.strip("/")
    parts = spec.strip("/").split("/")
    return "/".join(parts[:2]), "/".join(parts[2:])


def hub_folder(spec: str, revision: Optional[str] = None) -> Path:
    """Download a Hub repo or one of its subfolders (only that subfolder) and return its local path."""
    from huggingface_hub import snapshot_download

    repo, sub = parse_hub_spec(spec)
    root = Path(snapshot_download(repo_id=repo, revision=revision, allow_patterns=[f"{sub}/*"] if sub else None))
    return root / sub if sub else root


def is_native_dir(p: Path) -> bool:
    return p.is_dir() and (p / "model.pt").is_file() and (p / "config.yaml").is_file()


def is_hf_dir(p: Path) -> bool:
    return p.is_dir() and (p / "config.json").is_file()


def read_provenance(folder: Path) -> Dict[str, Any]:
    """`provenance.json`, with `launch_flags.txt` (one flag per line) filling in missing launch flags."""
    f = folder / "provenance.json"
    prov = json.loads(f.read_text()) if f.is_file() else {}
    lf = folder / "launch_flags.txt"
    if not prov.get("launch_flags") and lf.is_file():
        prov["launch_flags"] = [x.strip() for x in lf.read_text().splitlines() if x.strip().startswith("--")]
    return prov


def launch_flag(prov: Dict[str, Any], key: str) -> Optional[str]:
    """The value of `--state_config.<key>=` in the run's launch flags, or None."""
    for f in prov.get("launch_flags") or []:
        if f.startswith(f"--state_config.{key}="):
            return f.split("=", 1)[1]
    return None


def _number(v: Optional[str], cast):
    try:
        return cast(v) if v is not None else None
    except ValueError:
        return None


# ------------------------------------------------------------------------------- teacher, codebook
def resolve_teacher(prov: Dict[str, Any], override: Optional[str]) -> Optional[TeacherSpec]:
    """The teacher of a LIFT model: `override`, else the one its provenance names.

    `override` is a local directory (native or HF format), 'org/name@revision' (a public HF model, e.g.
    an OLMo 2 stage-1 checkpoint), or a Hub spec. A provenance teacher is a public HF model at a
    revision, a Hub spec, or one of our training checkpoints, which maps to its folder in `TEACHER_REPO`.
    """
    if override:
        p = Path(override)
        if is_native_dir(p) or is_hf_dir(p):
            return TeacherSpec("local", str(p.resolve()))
        if "@" in override:
            name, rev = override.split("@", 1)
            return TeacherSpec("hf", name, rev)
        return TeacherSpec("hub", override)
    t = prov.get("teacher")
    if not t:
        return None
    name, rev = t[0], (t[1] if len(t) > 1 else "")
    if rev:
        return TeacherSpec("hf", name, rev)
    if name.startswith(TEACHER_REPO + "/"):
        return TeacherSpec("hub", name)
    for tail, sub in TEACHERS_ON_HUB.items():
        if name.endswith(tail):
            return TeacherSpec("hub", f"{TEACHER_REPO}/{sub}")
    raise ValueError(f"unknown teacher {name!r} in provenance; pass a teacher explicitly")


def codebook_dirs(folder: Optional[Path] = None) -> List[Path]:
    """Where codebooks are looked up, in order: $LIFT_CODEBOOKS, the repository's codebooks/, the model folder."""
    dirs = [Path(os.environ["LIFT_CODEBOOKS"])] if os.environ.get("LIFT_CODEBOOKS") else []
    return dirs + [REPO_ROOT / "codebooks"] + ([folder] if folder else [])


def resolve_codebook(
    prov: Dict[str, Any], override: Optional[str], folder: Optional[Path] = None
) -> Optional[Tuple[str, int]]:
    """The codebook the teacher's top-k distribution was quantised with in training, as (path, levels).

    `override` is 'path[:levels]' or 'none'. Otherwise the run's launch flags name the file
    (`--state_config.vsv_quant_codebook`), found by its name in `codebook_dirs`, or as `codebook.npy`
    in the model folder (training-checkpoint folders ship it). A run trained on the raw teacher head
    names none and gets None.
    """
    if override:
        if override.lower() == "none":
            return None
        path, _, levels = override.partition(":")
        return str(Path(path).resolve()), int(levels or CODEBOOK_LEVELS)
    name = launch_flag(prov, "vsv_quant_codebook")
    if not name:
        return None
    levels = _number(launch_flag(prov, "vsv_quant_levels"), int) or CODEBOOK_LEVELS
    base = Path(name).name
    for d in codebook_dirs(folder):
        if (d / base).is_file():
            return str(d / base), levels
    if folder and (folder / "codebook.npy").is_file():
        return str(folder / "codebook.npy"), levels
    raise FileNotFoundError(f"codebook {base} not found in {[str(d) for d in codebook_dirs(folder)]}")


# ------------------------------------------------------------------------------------------- load
def load_model(
    spec: str,
    device: str = "cuda",
    dtype: Optional[torch.dtype] = None,
    *,
    revision: Optional[str] = None,
    top_k: Optional[int] = None,
    temperature: Optional[float] = None,
    teacher: Optional[str] = None,
    codebook: Optional[str] = None,
) -> Loaded:
    """Load `spec` (see the module docstring) onto `device`.

    dtype=None keeps the float32 weights, except under flash attention, which needs bfloat16. The
    perplexity protocol passes torch.bfloat16. `top_k` / `temperature` override the state channel's;
    `teacher` / `codebook` override what `load_teacher` uses.
    """
    from olmo.config import ModelConfig
    from olmo.hf_import import (
        PAPER_TEMPERATURE,
        PAPER_TOP_K,
        lift_state_config,
        load_lift_hf_as_native,
        load_olmo2_hf_as_native,
    )
    from olmo.model import OLMo
    from olmo.state_vector_model import StateVectorOLMo
    from olmo.tokenizer import Tokenizer

    p = Path(spec)
    if is_native_dir(p):
        folder, source, hf_tokenizer = p.resolve(), str(p.resolve()), DEFAULT_HF_TOKENIZER
        prov = read_provenance(folder)
        mcfg = ModelConfig.load(folder / "config.yaml", key="model", validate_paths=False)
        mcfg.init_device = "cpu"
        sd = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        tokenizer = Tokenizer.from_checkpoint(str(folder))
        kind = "lift" if "state_fusion.sv_proj.weight" in sd else "plain"
        if kind == "lift":
            k = top_k or _number(launch_flag(prov, "vsv_top_k"), int) or PAPER_TOP_K
            t = temperature or _number(launch_flag(prov, "vsv_temperature"), float) or PAPER_TEMPERATURE
            model = StateVectorOLMo(mcfg, lift_state_config(k, t), init_params=True)
        else:
            model = OLMo(mcfg, init_params=False)
        model.load_state_dict(sd, strict=True)
        del sd
        if dtype is None and mcfg.flash_attention:
            dtype = torch.bfloat16  # flash attention runs only in half precision
        model = (model.to(device=device, dtype=dtype) if dtype is not None else model.to(device)).eval()
        train_ctx = int(mcfg.max_sequence_length)
    else:
        folder = p.resolve() if is_hf_dir(p) else hub_folder(spec, revision)
        source, hf_tokenizer = (spec if is_hf_dir(p) else f"{spec} ({folder})"), str(folder)
        prov = read_provenance(folder)
        cj = json.loads((folder / "config.json").read_text())
        kind = "lift" if cj.get("model_type") == "lift" else "plain"
        if kind == "lift":
            model = load_lift_hf_as_native(folder, device, dtype, top_k=top_k, temperature=temperature)
        else:
            model = load_olmo2_hf_as_native(folder, device, dtype)
        tokenizer = Tokenizer.from_file(
            str(folder / "tokenizer.json"), eos_token_id=cj["eos_token_id"], pad_token_id=cj["pad_token_id"]
        )
        train_ctx = int(cj["max_position_embeddings"])

    loaded = Loaded(
        model=model,
        kind=kind,
        tokenizer=tokenizer,
        train_ctx=train_ctx,
        source=source,
        folder=folder,
        state_config=getattr(model, "state_config", None) if kind == "lift" else None,
        provenance=prov,
        hf_tokenizer=hf_tokenizer,
        codebook_override=codebook,
    )
    if kind == "lift":
        loaded.teacher = resolve_teacher(prov, teacher)
    return loaded


def load_teacher(loaded: Loaded, device: str = "cuda"):
    """The frozen teacher of a LIFT model, as a `TeacherModelManager`, with its codebook switched on.

    Native and Hub teachers both run the native `OLMo` forward in bfloat16: a Hub teacher is downloaded
    and handed to the manager as a local HF-format directory, which it loads through `olmo.hf_import`.
    """
    from olmo.teacher_model import TeacherModelManager, set_eval_topk_quantisation

    t = loaded.teacher
    if t is None:
        raise ValueError(f"{loaded.source} names no teacher; pass one explicitly")
    cb = resolve_codebook(loaded.provenance, loaded.codebook_override, loaded.folder)
    if cb is None and not loaded.provenance and not loaded.codebook_override:
        log.warning("no provenance and no codebook given: the teacher's top-k is fed unquantised")
    loaded.codebook = cb
    set_eval_topk_quantisation(cb[0] if cb else None, cb[1] if cb else 0)

    name = str(hub_folder(t.name)) if t.kind == "hub" else t.name
    TeacherModelManager.reset()
    return TeacherModelManager.get_instance(
        model_name=name, revision=t.revision, device=device, compile_model=False
    )
