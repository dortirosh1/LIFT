#!/usr/bin/env python3
"""Arithmetic (`long_simple`: 2 to 10 single-digit operands, + and -), scored in bits per byte.

    python evaluation/arithmetic/run.py --model dorti/LIFT-135M --mode own --samples-per-bin 1000 --seed 42
    python evaluation/arithmetic/run.py --model dorti/LIFT-baselines/135M/transformer-token-matched/seed6198

bits_per_byte = teacher-forced -log2 P(answer) / bytes(answer), pooled over the corpus (total nats over
total bytes). The answer scored is " <label>" after a 3-shot prompt. Sampling is stratified:
`--samples-per-bin` expressions at each operand count. `accuracy_tf` (argmax over the answer positions)
is recorded too. `--with-generation` adds a greedy generation pass (parse rate and exact match).

Modes of a LIFT model (a Transformer has one):
  own        the model's own states, one position at a time (inference)
  none       the learned dummy state at every position, one parallel pass ("LIFT w/o states")
  teacher    the frozen teacher's top-k distribution as the state
  pp0..pp5   parallel prefill: the prompt in R+1 parallel passes, R of them refinements, then the answer
             with the model's own states (the prefill-modes table of the paper)
"""

import argparse
import json
import logging
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from arithmetic import ArithmeticDataset  # noqa: E402
from presets import DATASET_CONFIGS, build_few_shot_prompt  # noqa: E402
from prefix_pins import check_pinned_prefix  # noqa: E402

from evaluation.load import load_model, load_teacher  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)

LN2 = math.log(2.0)
_INT_RE = re.compile(r"-?\d+")
# parallel prefill: the prompt in R+1 parallel passes, R of them refinements (see Scorer._pp_answer_logits)
PP_MODES = {"pp0": 0, "pp1": 1, "pp3": 3, "pp5": 5}
MODES = ("own", "none", "teacher", *PP_MODES)


def parse_first_int(gen_text: str) -> Tuple[Optional[int], bool]:
    """First integer on the FIRST LINE of a greedy generation -> (value, parsed?)."""
    m = _INT_RE.search(gen_text.split("\n")[0].strip())
    return (int(m.group()), True) if m else (None, False)


def _decode_generated(token_ids: List[int], tokenizer) -> str:
    eos_id = tokenizer.eos_token_id
    if eos_id in token_ids:
        token_ids = token_ids[: token_ids.index(eos_id)]
    return tokenizer.decode(token_ids).strip()


# =============================================================================
# Dataset
# =============================================================================
def build_samples(preset: str, samples_per_bin: int, lo: int, hi: int, seed: int) -> List[Dict]:
    """Stratified draw: `samples_per_bin` expressions at each operand count in [lo, hi].

    ArithmeticDataset's offline generator consumes the GLOBAL `random` module and only calls
    random.seed(seed) at the END of __init__, so the global RNG is seeded right before each
    construction for the draw to be reproducible.
    """
    out: List[Dict] = []
    for length in range(lo, hi + 1):
        bin_seed = seed * 100 + length
        random.seed(bin_seed)
        cfg = DATASET_CONFIGS[preset].copy()
        cfg.update(min_length=length, max_length=length, num_samples=samples_per_bin, seed=bin_seed, online=False)
        ds = ArithmeticDataset(**cfg)
        for i in range(len(ds)):
            s = ds[i]
            out.append(dict(query=s["query"], label=str(s["labels"]), length=length))
    return out


def build_few_shot(preset: str, n_shots: int, seed: int) -> str:
    cfg = DATASET_CONFIGS[preset].copy()
    cfg.update(num_samples=n_shots, seed=seed + 9999, online=False)
    return build_few_shot_prompt(ArithmeticDataset(**cfg), num_examples=n_shots)


# =============================================================================
# Scoring
# =============================================================================
class Scorer:
    """One loaded model in one input mode."""

    def __init__(self, model, tokenizer, kind: str, mode: str, teacher_mgr=None):
        self.model, self.tok, self.kind, self.mode = model, tokenizer, kind, mode
        self.teacher = teacher_mgr
        self.top_k = model.state_config.vsv_top_k if kind == "lift" else None

    @torch.no_grad()
    def _dummy_forward(self, ids: torch.Tensor) -> torch.Tensor:
        """One parallel pass with the learned `dummy_state` at every position but 0 (`init_state`)."""
        m = self.model
        if getattr(m, "dummy_state", None) is None:
            raise SystemExit("--mode none needs a trained dummy_state on this model")
        B, T = ids.shape
        init = m.init_state.detach().view(1, 1, -1).expand(B, T, -1)
        mask = torch.ones(B, T, dtype=torch.bool, device=ids.device)
        return m(input_ids=ids, input_states=init, vsv_dummy_mask=mask).logits

    @torch.no_grad()
    def _pp_answer_logits(self, full_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
        """Parallel prefill. The prompt is read in parallel: pass 0 with the learned dummy state at every
        position but 0 (= `none`), then R refinement passes, each fed at every position after the first
        the state the previous pass predicted at the preceding position. The answer is self-fed one
        token at a time from the final pass's cache and last-position distribution, as in `own`."""
        m = self.model
        R = PP_MODES[self.mode]
        ids = full_ids[:, :prompt_len]
        B, T = ids.shape
        dt = m.transformer.wte.weight.dtype
        states = m.dummy_state.detach().to(dt).view(1, 1, -1).expand(B, T, -1).clone()
        states[:, 0] = m.init_state.detach().to(dt)
        out = m(input_ids=ids, input_states=states, use_cache=(R == 0))
        for r in range(R):
            nxt = torch.empty_like(states)
            nxt[:, 0] = m.init_state.detach().to(dt)
            if T > 1:
                nxt[:, 1:] = m.vsv_state_from_logits(out.logits[:, :-1]).to(dt)
            states = nxt
            out = m(input_ids=ids, input_states=states, use_cache=(r == R - 1))
        prev, kv = out.logits[:, -1], out.attn_key_values
        outs = [prev]
        for t in range(prompt_len, full_ids.shape[1] - 1):  # answer tokens that predict a later one
            st = m.vsv_state_from_logits(prev.unsqueeze(1)).to(dt)
            o = m(
                input_ids=full_ids[:, t : t + 1],
                input_states=st,
                past_key_values=kv,
                use_cache=True,
                last_logits_only=True,
            )
            prev, kv = o.logits[:, -1], o.attn_key_values
            outs.append(prev)
        return torch.stack(outs, dim=1)[0].float()

    @torch.no_grad()
    def answer_logits(self, full_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
        """Logits at the positions that PREDICT the answer tokens: [prompt_len-1, full_len-1)."""
        if self.kind == "plain":
            logits = self.model(full_ids).logits
        elif self.mode == "none":
            logits = self._dummy_forward(full_ids)
        elif self.mode in PP_MODES:
            return self._pp_answer_logits(full_ids, prompt_len)
        elif self.mode == "teacher":
            vals, idx, _ = self.teacher.extract_topk_logits(full_ids, self.top_k, microbatch_size=1)
            logits = self.model(full_ids, vsv_logits=vals, vsv_indices=idx).logits
        else:  # own states: the state cascade is self-fed, so this is sequential
            logits, _, _ = self.model.forward_autoregressive(full_ids)
        return logits[0, prompt_len - 1 : full_ids.shape[1] - 1, :].float()

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new: int) -> str:
        if self.kind == "plain":
            out = self.model.generate(prompt_ids, max_steps=max_new, beam_size=1)
            ids = out.token_ids[0, 0, :].tolist()
        elif self.mode == "own":
            out = self.model.generate(
                prompt_ids, max_steps=max_new, beam_size=1, prompt_state_mode="autoregressive"
            )
            ids = out.token_ids[0, 0, :].tolist()
        elif self.mode == "none":
            cur, ids = prompt_ids, []
            for _ in range(max_new):
                nxt = self._dummy_forward(cur)[:, -1, :].argmax(dim=-1)
                if nxt.item() == self.tok.eos_token_id:
                    break
                ids.append(nxt.item())
                cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
        else:  # teacher: re-run the teacher over the growing sequence each step
            cur, ids = prompt_ids, []
            for _ in range(max_new):
                vals, idx, _ = self.teacher.extract_topk_logits(cur, self.top_k, microbatch_size=1)
                nxt = self.model(cur, vsv_logits=vals, vsv_indices=idx).logits[:, -1, :].argmax(dim=-1)
                if nxt.item() == self.tok.eos_token_id:
                    break
                ids.append(nxt.item())
                cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
        return _decode_generated(ids, self.tok)


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="native checkpoint dir or Hub spec (see evaluation/load.py)")
    ap.add_argument("--mode", default="own", choices=list(MODES))
    ap.add_argument("--preset", default="long_simple", choices=list(DATASET_CONFIGS))
    ap.add_argument("--samples-per-bin", type=int, default=1000)
    ap.add_argument("--length-min", type=int, default=None)
    ap.add_argument("--length-max", type=int, default=None)
    ap.add_argument("--few-shot", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--with-generation", action="store_true", help="also run greedy generation (slower)")
    ap.add_argument("--gen-max-new-tokens", type=int, default=8)
    ap.add_argument("--teacher", default=None, help="teacher override (see evaluation/load.py)")
    ap.add_argument("--codebook", default=None, help="codebook override: path[:levels], or 'none'")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="output JSON (default: results/arithmetic/<name>_<mode>.json)")
    args = ap.parse_args()

    preset_cfg = DATASET_CONFIGS[args.preset]
    lo = args.length_min if args.length_min is not None else preset_cfg["min_length"]
    hi = args.length_max if args.length_max is not None else preset_cfg["max_length"]
    if (lo, hi) != (2, 10):
        log.warning("length range %d-%d is not the paper's 2-10: the few-shot prefix depends on it", lo, hi)
    samples = build_samples(args.preset, args.samples_per_bin, lo, hi, args.seed)
    few_shot = build_few_shot(args.preset, args.few_shot, args.seed)
    check_pinned_prefix(args.preset, args.seed, lo, hi, few_shot, args.few_shot, warn=log.warning)
    log.info(f"[{args.preset}] {len(samples)} samples ({args.samples_per_bin}/bin x lengths {lo}-{hi})")
    log.info(f"few-shot prefix:\n{few_shot}")

    if args.with_generation and args.mode in PP_MODES:
        raise SystemExit("--with-generation is not implemented for the parallel-prefill modes")
    m = load_model(args.model, args.device, None, teacher=args.teacher, codebook=args.codebook)
    mode = args.mode
    if m.kind == "plain" and args.mode != "own":
        raise SystemExit("a plain model has a single mode (own)")
    teacher_mgr = load_teacher(m, args.device) if (m.kind == "lift" and mode == "teacher") else None
    tokenizer = m.tokenizer
    scorer = Scorer(m.model, tokenizer, m.kind, mode, teacher_mgr)

    recs: List[Dict] = []
    t0 = time.time()
    for s in tqdm(samples, desc=f"{args.model}/{args.mode}"):
        prompt = few_shot + s["query"]
        cont = f" {s['label']}"  # the space matches build_few_shot_prompt's "<query> <label>\n"
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        a_ids = tokenizer.encode(cont, add_special_tokens=False)
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device=args.device)
        answer_t = torch.tensor(a_ids, dtype=torch.long, device=args.device)
        full_t = torch.cat([prompt_t, answer_t.unsqueeze(0)], dim=1)

        logits = scorer.answer_logits(full_t, len(p_ids))
        logp = F.log_softmax(logits, dim=-1).gather(1, answer_t.unsqueeze(-1)).squeeze(-1)
        nll_nats = float(-logp.sum().item())
        acc_tf = bool((logits.argmax(-1) == answer_t).all().item())

        rec = dict(
            length=s["length"],
            query=s["query"],
            label=s["label"],
            nll_nats=nll_nats,
            answer_tokens=len(a_ids),
            bytes_cont=len(cont.encode("utf-8")),
            bytes_label=len(s["label"].encode("utf-8")),
            acc_tf=acc_tf,
        )
        if args.with_generation:
            gen_text = scorer.generate(prompt_t, args.gen_max_new_tokens)
            parsed, ok = parse_first_int(gen_text)
            rec.update(gen=gen_text, parsed=parsed, parse_ok=ok, acc_gen=bool(ok and parsed == int(s["label"])))
        recs.append(rec)

    def agg(rows: List[Dict]) -> Dict:
        n = len(rows)
        if n == 0:
            return {}
        nll = sum(r["nll_nats"] for r in rows)
        out = dict(
            n=n,
            accuracy_tf=sum(r["acc_tf"] for r in rows) / n,
            # corpus-level: total nats over total bytes, not a mean of per-sample BPB
            bits_per_byte=nll / (LN2 * sum(r["bytes_cont"] for r in rows)),
            bits_per_byte_label_only=nll / (LN2 * sum(r["bytes_label"] for r in rows)),
            nll_nats_per_sample=nll / n,
        )
        if args.with_generation:
            n_parsed = sum(r["parse_ok"] for r in rows)
            n_right = sum(r["acc_gen"] for r in rows)
            out.update(
                parse_rate=n_parsed / n,
                accuracy_gen=n_right / n,  # an unparseable generation counts as wrong
                accuracy_gen_given_parsed=(n_right / n_parsed) if n_parsed else None,
            )
        return out

    summary = dict(
        model=args.model,
        mode=args.mode,
        source=m.source,
        preset=args.preset,
        samples_per_bin=args.samples_per_bin,
        length_min=lo,
        length_max=hi,
        few_shot=args.few_shot,
        seed=args.seed,
        num_samples=len(samples),
        teacher=(dict(name=m.teacher.name, revision=m.teacher.revision, codebook=m.codebook) if mode == "teacher" else None),
        **(dict(gen_max_new_tokens=args.gen_max_new_tokens) if args.with_generation else {}),
        eval_seconds=round(time.time() - t0, 1),
        overall=agg(recs),
        by_length={str(L): agg([r for r in recs if r["length"] == L]) for L in range(lo, hi + 1)},
        samples=recs,
    )
    name = args.model.rstrip("/").replace("/", "_").replace(":", "_")[-80:]
    out = Path(args.out or f"results/arithmetic/{name}_{args.mode}_{args.preset}_n{args.samples_per_bin}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    o = summary["overall"]
    print(f"\n{args.model} {args.mode}: BPB {o['bits_per_byte']:.4f}  (n={o['n']})  -> {out}")
    for L in range(lo, hi + 1):
        b = summary["by_length"][str(L)]
        print(f"{L:>4} {b['n']:>6} {b['bits_per_byte']:>8.4f}")


if __name__ == "__main__":
    main()
