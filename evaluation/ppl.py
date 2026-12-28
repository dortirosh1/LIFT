"""Perplexity on a validation set, the paper's protocol.

    python evaluation/ppl.py --model dorti/LIFT-135M --mode own none teacher
    python evaluation/ppl.py --model dorti/LIFT-baselines/135M/transformer-token-matched/seed6198
    python evaluation/ppl.py --model dorti/LIFT-135M --data $LIFT_DATA/eval/wikitext_103_val.npy --n-seq 63

Eval set: a raw uint32 token file (despite the .npy extension) cut into 1,024-token chunks, of which
`--n-seq` are drawn without replacement by numpy's `default_rng(0)`. The default, every chunk, is the
paper's C4 number: the 971 chunks of `$LIFT_DATA/eval/c4_en_val.npy`. The per-source appendix table
used 10% of each source's chunks, at least 50. The draw depends on `--n-seq`; `--limit N` scores
only the first N sequences of that same draw.

PPL = exp(mean over sequences of the per-sequence mean token cross-entropy). Weights are bfloat16
under bfloat16 autocast, and the cross-entropy is computed in float32.

Modes of a LIFT model (a Transformer has one):
  own      the model feeds back its own states, one token at a time with a KV cache (inference).
  none     "LIFT w/o states": one parallel pass with the learned dummy state at every position but 0.
  teacher  the frozen teacher's top-k distribution, snapped to the training codebook, as the state.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.load import load_model, load_teacher  # noqa: E402

DTYPE = torch.bfloat16
SEQ_LEN, SEED = 1024, 0
OWN_BS = 50  # own-state mode runs SEQ_LEN sequential forwards, so its batch is wide
NONE_BS = 8
PLAIN_BS = 4
TEACHER_BS = 4  # bounds the (B, T, vocab) float32 teacher logits
TEACHER_MB = 2


def default_data() -> str:
    return str(Path(os.environ.get("LIFT_DATA", "data")) / "eval" / "c4_en_val.npy")


def load_eval_set(path: str, n_seq: int | None = None, limit: int | None = None) -> torch.Tensor:
    """(n, SEQ_LEN) token ids: `n_seq` chunks (default: all) drawn with default_rng(0), first `limit` kept."""
    arr = np.memmap(path, dtype=np.uint32, mode="r")
    n_chunks = len(arr) // SEQ_LEN
    n_seq = n_chunks if n_seq is None else n_seq
    starts = np.random.default_rng(SEED).choice(n_chunks, size=n_seq, replace=False) * SEQ_LEN
    starts = starts[:limit] if limit else starts
    return torch.from_numpy(np.stack([np.asarray(arr[s : s + SEQ_LEN], dtype=np.int64) for s in starts]))


def ce_per_position(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """(B, T-1) float32 cross-entropy of each next token."""
    B, T = ids.shape
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]).float(), ids[:, 1:].reshape(-1), reduction="none"
    ).view(B, T - 1)


def ppl_of(ce: torch.Tensor) -> float:
    return torch.exp(ce.mean(-1).mean()).item()


@torch.no_grad()
def run_own(model, ids_all: torch.Tensor, device: str) -> torch.Tensor:
    ce = []
    for i in range(0, len(ids_all), OWN_BS):
        ids = ids_all[i : i + OWN_BS].to(device)
        B, T = ids.shape
        state = model.init_state.data.view(1, 1, -1).expand(B, 1, -1).clone()
        kv, per_pos = None, []
        with torch.autocast("cuda", enabled=True, dtype=DTYPE):
            for pos in range(T):
                out = model(ids[:, pos : pos + 1], input_states=state, past_key_values=kv, use_cache=True)
                if pos < T - 1:
                    per_pos.append(
                        F.cross_entropy(out.logits.squeeze(1).float(), ids[:, pos + 1], reduction="none")
                    )
                state = model.vsv_state_from_logits(out.logits[:, -1:, :])
                kv = out.attn_key_values
        ce.append(torch.stack(per_pos, dim=1).cpu())
        del kv, out
        torch.cuda.empty_cache()
    return torch.cat(ce)


def dummy_states(model, ids: torch.Tensor) -> torch.Tensor:
    """(B, T, d): init_state at position 0, the learned dummy state everywhere else."""
    B, T = ids.shape
    d = model.config.d_model
    st = model.dummy_state.data.to(DTYPE).view(1, 1, d).expand(B, T, d).clone()
    st[:, 0, :] = model.init_state.data.to(DTYPE)
    return st


@torch.no_grad()
def run_none(model, ids_all: torch.Tensor, device: str) -> torch.Tensor:
    ce = []
    for i in range(0, len(ids_all), NONE_BS):
        ids = ids_all[i : i + NONE_BS].to(device)
        with torch.autocast("cuda", enabled=True, dtype=DTYPE):
            out = model(input_ids=ids, input_states=dummy_states(model, ids))
        ce.append(ce_per_position(out.logits, ids).cpu())
        del out
        torch.cuda.empty_cache()
    return torch.cat(ce)


@torch.no_grad()
def run_teacher(model, teacher, ids_all: torch.Tensor, device: str) -> torch.Tensor:
    ce = []
    k = model.state_config.vsv_top_k
    for i in range(0, len(ids_all), TEACHER_BS):
        ids = ids_all[i : i + TEACHER_BS].to(device)
        vals, idx = teacher.extract_topk_logits(ids, k, microbatch_size=TEACHER_MB)[:2]
        with torch.autocast("cuda", enabled=True, dtype=DTYPE):
            out = model(input_ids=ids, vsv_logits=vals, vsv_indices=idx)
        ce.append(ce_per_position(out.logits, ids).cpu())
        del out, vals, idx
    torch.cuda.empty_cache()
    return torch.cat(ce)


@torch.no_grad()
def run_plain(model, ids_all: torch.Tensor, device: str) -> torch.Tensor:
    ce = []
    for i in range(0, len(ids_all), PLAIN_BS):
        ids = ids_all[i : i + PLAIN_BS].to(device)
        with torch.autocast("cuda", enabled=True, dtype=DTYPE):
            out = model(input_ids=ids)
        ce.append(ce_per_position(out.logits, ids).cpu())
        del out
        torch.cuda.empty_cache()
    return torch.cat(ce)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="checkpoint dir, HF folder or Hub spec (see evaluation/load.py)")
    ap.add_argument("--mode", nargs="+", default=["own"], choices=["own", "none", "teacher"])
    ap.add_argument("--data", default=default_data(), help="token file (default: $LIFT_DATA/eval/c4_en_val.npy)")
    ap.add_argument("--n-seq", type=int, default=None, help="chunks to draw (default: all)")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N drawn sequences")
    ap.add_argument(
        "--teacher",
        default=None,
        help="teacher for --mode teacher (default: the one the model's provenance names, from the Hub; see "
        "evaluation/load.py resolve_teacher). The paper used native teachers; in our tests a Hub teacher "
        "gives bit-identical results.",
    )
    ap.add_argument("--codebook", default=None, help="codebook override: path[:levels], or 'none'")
    ap.add_argument("--out", default=None, help="JSON: PPL per mode and per-sequence mean cross-entropy")
    ap.add_argument("--per-token", default=None, help=".npz of the (n, 1023) cross-entropy per mode")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    ids_all = load_eval_set(a.data, a.n_seq, a.limit)
    m = load_model(a.model, a.device, DTYPE, teacher=a.teacher, codebook=a.codebook)
    print(f"{m.kind} model {m.source}; {len(ids_all)} x {SEQ_LEN} tokens of {a.data}")
    modes = ["plain"] if m.kind == "plain" else a.mode
    res = dict(
        model=a.model,
        source=m.source,
        kind=m.kind,
        eval_set=dict(file=a.data, n_seq=a.n_seq, limit=a.limit, scored=len(ids_all), seq_len=SEQ_LEN, seed=SEED),
        results={},
    )
    run = dict(plain=run_plain, own=run_own, none=run_none)
    per_token = {}
    for mode in modes:
        t0 = time.time()
        if mode == "teacher":
            teacher = load_teacher(m, a.device)
            res["teacher"] = dict(name=m.teacher.name, revision=m.teacher.revision, codebook=m.codebook)
            ce = run_teacher(m.model, teacher, ids_all, a.device)
        else:
            ce = run[mode](m.model, ids_all, a.device)
        res["results"][mode] = dict(ppl=ppl_of(ce), ce=ce.mean(-1).mean().item(), per_seq_ce=ce.mean(-1).tolist())
        per_token[mode] = ce.numpy()
        print(f"{mode:8s} PPL {ppl_of(ce):9.4f}   [{time.time() - t0:.0f}s]", flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    if a.per_token:
        np.savez_compressed(a.per_token, **per_token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
