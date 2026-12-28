#!/usr/bin/env python
"""The paper's downstream columns for one model, from `run.py --suite ...` output.

    python evaluation/downstream/aggregate.py results/olmes/LIFT-135M/own [--json out.json]

Reads `<dir>/<tag>/metrics-all.jsonl` for every benchmark group of tasks.py. A group's value is OLMES's
OWN aggregate line when it writes one (`core_9mcqa::olmes`, `mmlu:rc::olmes`, ... primary metric
macro/micro), else the macro mean over its leaf tasks -- never a mean over mixed lines, which would
count rc with mc and the aggregates twice. Columns:

  mc         mean of Core 8 (core-9 without BoolQ), MMLU (cloze), basic skills          higher is better
  gen        mean of generative QA (CoQA, SQuAD, Jeopardy, NQ, DROP), TriviaQA, BBH CoT  higher is better
  bpb        mean of ARC, MMLU, basic-skills, MATH, HumanEval, MBPP bits per byte        lower is better
  basic_bpb  basic-skills bits per byte                                                  lower is better
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

AGGREGATE_METRICS = {"macro", "micro"}
STANDARD_METRICS = {"mc_or_rc"}  # OLMES's per-task standard line: reported, but not a leaf
HEADLINE = {
    "core9": "core_9mcqa::olmes",
    "basic_skills": "basic_skills::olmes",
    "mmlu_rc": "mmlu:rc::olmes",
    "mmlu_mc": "mmlu:mc::olmes",
    "agi_eval1": "agi_eval_english:1shot::olmes",
    "bbh_cot": "bbh:cot-v1::olmes",
    "minerva_math": "minerva_math::olmes",
    "mmlu_bpb": "mmlu:rc:bpb::olmes",
    "basic_skills_bpb": "basic_skills:rc:bpb::olmes",
    "arc_bpb": "arc:rc:bpb::olmes:full",
}
CORE8 = ["arc_challenge", "arc_easy", "csqa", "hellaswag", "openbookqa", "piqa", "socialiqa", "winogrande"]
MC_SUITES = ["core8", "mmlu_rc", "basic_skills"]
GEN_SUITES = ["olmo2_gen", "triviaqa", "bbh_cot"]
BPB_SUITES = ["arc_bpb", "mmlu_bpb", "basic_skills_bpb", "math_bpb", "humaneval_bpb", "mbpp_bpb"]


def read(root: Path):
    """{(tag, alias): {'value', 'metric', 'n'}} from <root>/<tag>/metrics-all.jsonl."""
    cells = {}
    for tag_dir in sorted(p for p in root.glob("*") if p.is_dir()):
        f = tag_dir / "metrics-all.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            m = json.loads(line)
            alias = m.get("task_config", {}).get("metadata", {}).get("alias") or m.get("task_name")
            cells[(tag_dir.name, alias)] = dict(
                value=m.get("metrics", {}).get("primary_score"),
                metric=m.get("task_config", {}).get("primary_metric") or "primary_score",
                n=m.get("num_instances"),
            )
    return cells


def suite_values(cells):
    """tag -> the group's headline value (OLMES's aggregate line, else the macro over its leaves)."""
    by_tag = defaultdict(dict)
    for (tag, alias), rec in cells.items():
        by_tag[tag][alias] = rec
    out = {}
    for tag, recs in by_tag.items():
        aggs = {a: r for a, r in recs.items() if (r.get("metric") or "") in AGGREGATE_METRICS}
        if aggs:
            head = HEADLINE.get(tag)
            out[tag] = aggs[head]["value"] if head in aggs else aggs[sorted(aggs)[0]]["value"]
        else:
            leaves = [
                r["value"]
                for r in recs.values()
                if (r.get("metric") or "") not in AGGREGATE_METRICS | STANDARD_METRICS
            ]
            out[tag] = None if (not leaves or any(v is None for v in leaves)) else sum(leaves) / len(leaves)
    return out


def columns(root: Path) -> dict:
    cells = read(root)
    out = suite_values(cells)
    v = [cells.get(("core9", f"{t}::olmes"), {}).get("value") for t in CORE8]
    out["core8"] = None if any(x is None for x in v) else sum(v) / len(v)
    out["boolq"] = cells.get(("core9", "boolq::olmes"), {}).get("value")
    for col, suites in (("mc", MC_SUITES), ("gen", GEN_SUITES), ("bpb", BPB_SUITES)):
        vals = [out.get(s) for s in suites]
        out[col] = None if any(x is None for x in vals) else sum(vals) / len(vals)
    out["basic_bpb"] = out.get("basic_skills_bpb")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    c = columns(a.dir)
    for k in ("mc", "gen", "bpb", "basic_bpb"):
        v = c.get(k)
        print(f"{k:10s} {'missing' if v is None else (f'{100 * v:.1f}' if k in ('mc', 'gen') else f'{v:.3f}')}")
    if a.json:
        a.json.write_text(json.dumps(c, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
