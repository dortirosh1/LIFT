#!/usr/bin/env python
"""Run OLMES downstream tasks on a LIFT or plain model, in one inference mode.

    python evaluation/downstream/run.py --model dorti/LIFT-135M --mode own --suite paper --output-dir results/olmes/LIFT-135M/own
    python evaluation/downstream/run.py --model dorti/LIFT-135M --mode own --task arc_easy:rc::olmes --limit 40 --output-dir out
    python evaluation/downstream/run.py --prefetch --suite paper       # download the task datasets only

Everything downstream of the model -- task construction, few-shot contexts, request building, metrics,
output files -- is OLMES's own `run_eval`; this script swaps its model loader for `olmes_lm.build_lm` so
the outputs are the files OLMES writes for any HF model (`metrics-all.jsonl`,
`task-NNN-<task>-metrics.json`, `-predictions.jsonl`). `--suite paper` runs one output subdirectory per
benchmark group (see tasks.py), the layout aggregate.py reads.

Modes: own (LIFT's own states), none (LIFT w/o states), teacher (teacher states, loglikelihood only),
plain (a Transformer), pp0/pp1/pp3/pp5 (parallel prefill with R refinement passes).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("downstream")


def _stub_vllm() -> None:
    """Keep OLMES's import of vllm from probing the GPUs.

    `oe_eval.utilities.model_utils` imports the vLLM wrapper unconditionally, and vllm's platform
    resolution calls NVML at import time, which can raise inside a SLURM cgroup. lm-eval guards its own
    vllm import with `except ModuleNotFoundError`, so a stub package that exposes the two names it reads
    makes that guard fire cleanly. Nothing here uses vllm.
    """
    import types

    if "vllm" in sys.modules:
        return
    m = types.ModuleType("vllm")
    m.LLM = object  # type: ignore[attr-defined]
    m.SamplingParams = object  # type: ignore[attr-defined]
    m.__stub__ = True  # type: ignore[attr-defined]
    sys.modules["vllm"] = m


def _stub_pygsheets() -> None:
    """Keep `oe_eval.run_eval` from importing pygsheets (Google-Sheets export, never used here).

    `run_eval.py` imports it at module level through a chain (google_auth_oauthlib -> oauthlib) that is
    broken on some installs. `--gsheet` is never passed, so a stub exposing the one name run_eval reads
    is exact."""
    import types

    if "pygsheets" in sys.modules:
        return
    m = types.ModuleType("pygsheets")
    m.__stub__ = True  # type: ignore[attr-defined]

    def authorize(*a, **k):  # pragma: no cover - only reached with --gsheet
        raise RuntimeError("pygsheets is stubbed out; Google-Sheets export is not supported")

    m.authorize = authorize  # type: ignore[attr-defined]
    sys.modules["pygsheets"] = m


_stub_vllm()
_stub_pygsheets()


def _patch_num_tokens() -> None:
    """Fix OLMES recording `num_tokens=1` for every unmasked loglikelihood request.

    `HFLM_Verbose._unmask_tokens` returns `Ellipsis` as the label mask whenever no token needs
    unmasking. `_loglikelihood_tokens_verbose` then records `num_tokens = len(cont_toks[target_mask])`
    on a `[1, seq]` tensor, and `cont_toks[Ellipsis]` is that same 2-D tensor, so `len` returns 1.

    `sum_logits`, `num_chars` and `is_greedy` come from the same mask and are correct, so bits-per-byte,
    acc_per_char, exact match, F1 and pass@k are unaffected; only `acc_per_token` and
    `logits_per_token` (which divide by the count) are wrong -- the primary metric of the
    `basic_skills_*:rc::olmes` tasks. Returning the real all-True mask fixes the count and selects
    exactly the elements `Ellipsis` did, so no other value changes.
    """
    import torch
    from oe_eval.models.eleuther_huggingface import HFLM_Verbose

    def _unmask_tokens(self, tokens):
        mask = tokens >= 0
        if mask.all():
            return (tokens, mask)
        return (torch.where(mask, tokens, tokens + self.tokenizer_size), mask)

    HFLM_Verbose._unmask_tokens = _unmask_tokens


def _patch_long_continuations() -> None:
    """Score a gold continuation longer than the window on its first `max_length` tokens instead of
    asserting.

    `_loglikelihood_tokens_verbose` asserts `len(continuation_enc) <= self.max_length`. The MATH
    bits-per-byte tasks score the whole gold solution, and a few solutions exceed 1,024 tokens, so a
    1,024-context model would die on the assertion. Right-truncating those continuations scores their
    first `max_length` tokens against the doc's full byte count (an underestimate of those docs' bits,
    the same for every model at that context). The count is kept on the LM
    (`truncated_continuations`) and written to run_meta.json.
    """
    from oe_eval.models.eleuther_huggingface import HFLM_Verbose

    orig = HFLM_Verbose._loglikelihood_tokens_verbose

    def patched(self, requests, *args, **kwargs):
        ml = int(self.max_length)
        out, n = [], 0
        for key, ctx, cont in requests:
            if len(cont) > ml:
                n += 1
                cont = cont[:ml]
            out.append((key, ctx, cont))
        if n:
            self.truncated_continuations = getattr(self, "truncated_continuations", 0) + n
            log.warning(
                "%d continuation(s) longer than the %d-token window were right-truncated for scoring", n, ml
            )
        return orig(self, out, *args, **kwargs)

    HFLM_Verbose._loglikelihood_tokens_verbose = patched


def resolve_tasks(names, overrides=None):
    """Mirror oe_eval/launch.py: expand suites, look named configs up in TASK_CONFIGS, keep the alias,
    then apply the CLI overrides (limit, num_shots, ...) ON TOP of each config -- launch.py's order.

    run_eval's own `--limit`/`--num-shots` are DEFAULTS that a task config's own value beats, so
    passing them only there does nothing for a task like hellaswag:rc::olmes (limit 1000 in its
    config) or gsm8k::olmes (num_shots 8)."""
    import copy

    from oe_eval.configs.task_suites import TASK_SUITE_CONFIGS
    from oe_eval.configs.tasks import TASK_CONFIGS
    from oe_eval.utils import parse_args_string, update_nested_dict

    def expand(name):
        if name in TASK_SUITE_CONFIGS:
            out = []
            for t in TASK_SUITE_CONFIGS[name]["tasks"]:
                out += expand(t)
            return out
        return [name]

    flat = []
    for n in names:
        flat += expand(n)
    configs = []
    for task in flat:
        if task in TASK_CONFIGS:
            cfg = copy.deepcopy(TASK_CONFIGS[task])
            cfg.setdefault("metadata", {})["alias"] = task
        else:
            cfg = parse_args_string(task, "task_name")
            if cfg["task_name"] in TASK_CONFIGS:
                new = cfg
                cfg = copy.deepcopy(TASK_CONFIGS[new["task_name"]])
                del new["task_name"]
                cfg = update_nested_dict(cfg, new)
            else:
                log.warning("no config found for task %s, using the raw task", task)
        cfg.pop("gantry_args", None)  # launch.py strips this before run_eval
        if overrides:
            cfg = update_nested_dict(cfg, {k: v for k, v in overrides.items() if v is not None})
        configs.append(cfg)
    return configs


SHORT_CONTEXT = 1024  # a trained context this short gets the generation cap below
SHORT_CONTEXT_GEN_CAP = 256


def trained_context(spec: str) -> int:
    """The model's trained context without loading its weights."""
    import yaml

    p = Path(spec)
    if (p / "config.yaml").is_file():
        return int(yaml.safe_load((p / "config.yaml").read_text())["model"]["max_sequence_length"])
    if (p / "config.json").is_file():
        return int(json.loads((p / "config.json").read_text())["max_position_embeddings"])
    from evaluation.load import parse_hub_spec

    repo, sub = parse_hub_spec(spec)
    from huggingface_hub import hf_hub_download

    f = hf_hub_download(repo, f"{sub}/config.json" if sub else "config.json")
    return int(json.loads(Path(f).read_text())["max_position_embeddings"])


def cap_generation(configs, cap: int) -> list:
    """Cap every generation task's max_gen_toks at `cap` (in place); returns the tasks changed.

    For a 1024-context model OLMES's own budgets do not fit (HumanEval/MBPP ask for 1,024 generated
    tokens, GSM8K/BBH-CoT for 512). The cap keeps the prompt/generation split deterministic and the
    same for every model at that context."""
    import oe_eval.run_eval as R

    changed = []
    for cfg in configs:
        gk = cfg.get("generation_kwargs")
        explicit = int(gk.get("max_gen_toks", 0) or 0) if isinstance(gk, dict) else 0
        # The budget can live in the Task CLASS defaults rather than the config (minerva_math's
        # per-subject tasks), and OLMES merges config over class defaults recursively, so a partial
        # generation_kwargs here overrides just the one key.
        cls = R.TASK_REGISTRY.get(cfg["task_name"])
        default = int(
            ((getattr(cls, "TASK_CONFIG_DEFAULTS", {}) or {}).get("generation_kwargs") or {}).get(
                "max_gen_toks", 0
            )
            or 0
        )
        effective = explicit or default
        if effective > cap:
            changed.append((cfg.get("metadata", {}).get("alias", cfg["task_name"]), effective))
            cfg.setdefault("generation_kwargs", {})["max_gen_toks"] = cap
    return changed


def run_one(args, mode: str, tasks, output_dir: str, num_shots, state) -> None:
    import oe_eval.run_eval as R

    from olmes_lm import build_lm

    def load_model_patched(model_load_config: dict):
        bs = int(model_load_config.get("batch_size") or args.batch_size)
        # --max-length None means "the model's trained context": OLMES's own MODEL_DEFAULTS carry a
        # max_length that must not win here, so the CLI value is the only one consulted.
        if state["lm"] is None:
            t0 = time.time()
            state["lm"] = build_lm(
                args.model,
                mode,
                batch_size=bs,
                max_length=args.max_length,
                teacher=args.teacher,
                codebook=args.codebook,
                tokenizer=args.tokenizer,
            )
            log.info(
                "model %s mode=%s loaded in %.0fs (bs=%d, max_length=%d)",
                args.model,
                mode,
                time.time() - t0,
                bs,
                state["lm"].max_length,
            )
        return state["lm"]

    R.load_model = load_model_patched  # run_eval resolves the name at call time
    R.MODEL_DEFAULTS["mode"] = None  # hash_dict refuses model-config keys it has no default for

    window = args.max_length if args.max_length is not None else trained_context(args.model)
    gen_cap = args.max_gen_toks_cap
    if gen_cap is None and window <= SHORT_CONTEXT:
        gen_cap = SHORT_CONTEXT_GEN_CAP
    task_configs = resolve_tasks(tasks, {"limit": args.limit, "num_shots": num_shots})
    capped = cap_generation(task_configs, gen_cap) if gen_cap else []
    if capped:
        log.info("context window %d: max_gen_toks capped at %d for %s", window, gen_cap, capped)

    cli = [
        "--model",
        args.model,
        "--model-type",
        "olmo-olmes",
        "--model-args",
        json.dumps({"mode": mode}),
        "--batch-size",
        str(args.batch_size),
        "--output-dir",
        output_dir,
        "--gpus",
        "1",
        "--num-workers",
        "1",
        "--task",
        *[json.dumps(c) for c in task_configs],
    ]
    if args.max_length is not None:
        cli += ["--max-length", str(args.max_length)]
    if args.limit is not None:
        cli += ["--limit", str(args.limit)]
    if num_shots is not None:
        cli += ["--num-shots", str(num_shots)]
    for a in args.olmes_arg:
        cli += a.split("=", 1) if a.startswith("--") and "=" in a else [a]
    ns = R._parser.parse_args(cli)
    os.makedirs(output_dir, exist_ok=True)
    meta = {
        "model": args.model,
        "mode": args.mode,
        "tasks": tasks,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "limit": args.limit,
        "num_shots": num_shots,
        "context_window": window,
        "max_gen_toks_cap": gen_cap,
        "max_gen_toks_capped_tasks": capped,
        "argv": sys.argv,
    }
    t0 = time.time()
    R.run_eval(vars(ns))
    lm = state["lm"]
    meta.update(
        effective_max_length=lm.max_length if lm else None,
        truncated_continuations=getattr(lm, "truncated_continuations", 0) if lm else None,
        elapsed_s=round(time.time() - t0, 1),
        prefix_cache={"hits": lm.prefix_cache.hits, "misses": lm.prefix_cache.misses} if lm else None,
        gen_stats=lm.gen_stats if lm else None,
    )
    Path(output_dir, "run_meta.json").write_text(json.dumps(meta, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="native checkpoint dir or Hub spec (see evaluation/load.py)")
    ap.add_argument(
        "--mode", default="own", choices=["own", "none", "plain", "teacher", "pp0", "pp1", "pp3", "pp5"]
    )
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", nargs="+", help="OLMES task or suite names")
    g.add_argument("--suite", nargs="+", help="benchmark groups from tasks.py ('paper' = all twelve)")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=None, help="default: 32 (16 for generation groups)")
    ap.add_argument("--max-length", type=int, default=None, help="context window; default: the trained context")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--num-shots", type=int, default=None)
    ap.add_argument(
        "--max-gen-toks-cap",
        type=int,
        default=None,
        help=f"default: {SHORT_CONTEXT_GEN_CAP} when the context is <= {SHORT_CONTEXT}, else no cap",
    )
    ap.add_argument("--teacher", default=None, help="teacher override (teacher mode)")
    ap.add_argument("--codebook", default=None, help="codebook override (teacher mode)")
    ap.add_argument("--tokenizer", default=None, help="HF tokenizer (default: the Hub folder's, else dolma2)")
    ap.add_argument("--prefetch", action="store_true", help="only download the tasks' datasets, no model")
    ap.add_argument("--olmes-arg", action="append", default=[], help="extra raw OLMES CLI args")
    args = ap.parse_args()

    import oe_eval.run_eval as R
    import tasks as T

    _patch_num_tokens()
    _patch_long_continuations()

    if args.suite:
        groups = T.expand_groups(args.suite)
        jobs = [(tag, T.BENCH[tag][0], T.BENCH[tag][1].get("num_shots")) for tag in groups]
    else:
        jobs = [(None, args.task, None)]

    if args.prefetch:
        bad = []
        for _, tasks, ns in jobs:
            for cfg0 in resolve_tasks(tasks, {"limit": args.limit, "num_shots": args.num_shots or ns}):
                n = cfg0.get("metadata", {}).get("alias", cfg0["task_name"])
                try:
                    task = R.load_task(R.get_dict_with_defaults(cfg0, {}), None)
                    task.download()
                    log.info("ok %s", n)
                except Exception as e:  # noqa: BLE001
                    log.error("FAILED %s: %r", n, e)
                    bad.append(n)
        print("PREFETCH", "OK" if not bad else f"FAILED {bad}")
        return 0 if not bad else 1

    if not args.model or not args.output_dir:
        ap.error("--model and --output-dir are required unless --prefetch")
    mode = args.mode
    state = {"lm": None}  # one model load for every group
    bs_default = args.batch_size
    for tag, tasks, ns in jobs:
        args.batch_size = bs_default or (16 if tag in T.GEN_TAGS else 32)
        if state["lm"] is not None:  # each group runs as if in a fresh process
            state["lm"].start_run(args.batch_size)
        out = args.output_dir if tag is None else str(Path(args.output_dir) / tag)
        run_one(args, mode, tasks, out, args.num_shots if args.num_shots is not None else ns, state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
