#!/usr/bin/env python
"""Launch a training run of the paper from configs/runs.yaml, on one node.

    python scripts/launch.py --list
    python scripts/launch.py lift-135m --dry-run
    python scripts/launch.py lift-135m --phase 1 --seed 6198 --gpus 8 --save-root /data/lift_runs

A run is a list of phases (see the header of configs/runs.yaml). Each phase is one torchrun of
scripts/train_lift.py or scripts/train_plain.py on the size's base config, with the phase's flags as
--key=value overrides. The global batch is fixed by the config: the microbatch and the GPU count only set
the gradient accumulation.

Checkpoints are written to <save-root>/<run>/seed<seed>/phase<n>/. A later phase, and a run that branches
from another run, read their starting checkpoint from the same layout, so launch the run it branches
from first. The teacher is downloaded from the Hugging Face Hub into the local cache before torchrun
starts; --teacher PATH uses a local checkpoint instead (for example one trained with this script).
Training data is read from $LIFT_DATA (scripts/download_data.sh).

--config and --set exist for testing: --config replaces the base config and --set KEY=VALUE replaces a
flag (or, for KEY=null, a whole config section) after the registry's flags. The registry's flags still
set the run's length, so a 20-step smoke run is
    python scripts/launch.py lift-135m --phase 1 --config configs/smoke.yaml --gpus 1 --set stop_at=20
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs" / "runs.yaml"
SCRIPTS = {"lift": ROOT / "scripts" / "train_lift.py", "plain": ROOT / "scripts" / "train_plain.py"}
GRAFT = ROOT / "scripts" / "graft_plain_into_lift.py"
# State-config fields that select a teacher or its batching, not the model: not passed to the graft.
GRAFT_SKIP = (
    "teacher_model_name",
    "teacher_revision",
    "compile_teacher",
    "teacher_topk_microbatch_size",
    "vsv_quant_codebook",
)


def flag_str(x) -> str:
    """A YAML value as the command line spells it."""
    if x is True:
        return "true"
    if x is False:
        return "false"
    if x is None:
        return "null"
    return str(x)


def load_registry() -> dict:
    with open(REGISTRY) as f:
        return yaml.safe_load(f)


def seed_view(run: dict, seed: int) -> tuple[list, dict | None]:
    """The phases and the starting checkpoint of one seed of a run (`seed_phases` and a per-seed
    `branch_from` override the run's own where the paper's seeds were trained differently)."""
    phases = (run.get("seed_phases") or {}).get(seed, run["phases"])
    branch = run.get("branch_from")
    if branch is not None and "run" not in branch:  # a per-seed mapping
        if seed not in branch:
            sys.exit(f"seed {seed} has no starting checkpoint in this run; use one of {sorted(branch)}")
        branch = branch[seed]
    return phases, branch


def phase_dir(save_root: Path, run: str, seed: int, phase: int) -> Path:
    return save_root / run / f"seed{seed}" / f"phase{phase}"


def pick_microbatch(want: int, global_batch: int, gpus: int) -> int:
    """The largest microbatch <= `want` that divides the per-GPU batch."""
    if global_batch % gpus:
        sys.exit(f"the global batch {global_batch} is not divisible by {gpus} GPUs")
    per_gpu = global_batch // gpus
    return next(mb for mb in range(min(want, per_gpu), 0, -1) if per_gpu % mb == 0)


def hub_teacher(hub: dict, fetch: bool) -> dict[str, str]:
    """The state_config flags of a Hub teacher, downloading it into the Hugging Face cache when `fetch`.

    Our teachers (a subfolder of a repo) are passed as their local directory. A whole-repo teacher (the
    OLMo 2 checkpoints) is passed as name + revision and loaded through transformers, as in the paper.
    """
    sub = hub.get("subfolder")
    if not sub:
        if fetch:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=hub["repo"], revision=hub["revision"])
        return {"state_config.teacher_model_name": hub["repo"], "state_config.teacher_revision": hub["revision"]}
    if not fetch:
        return {"state_config.teacher_model_name": f"hub://{hub['repo']}@{hub['revision']}/{sub}"}
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=hub["repo"], revision=hub["revision"], allow_patterns=[f"{sub}/*"])
    return {"state_config.teacher_model_name": str(Path(path) / sub)}


def apply_sets(flags: dict, sets: list[str]) -> dict:
    """--set KEY=VALUE: replace KEY and everything below it (KEY.*), then add KEY=VALUE."""
    out = dict(flags)
    for s in sets:
        key, sep, value = s.partition("=")
        if not sep:
            sys.exit(f"--set wants KEY=VALUE, got {s!r}")
        for k in [k for k in out if k == key or k.startswith(key + ".")]:
            del out[k]
        out[key] = value
    return out


def build_phase(
    reg: dict,
    name: str,
    phase: int,
    seed: int,
    gpus: int,
    save_root: Path,
    *,
    mb: int | None = None,
    config: Path | None = None,
    sets: list[str] = (),
    teacher: str | None = None,
    fetch: bool = True,
) -> dict:
    """Everything one phase of one seed runs: the torchrun command, its environment, and the commands
    to run before it (a graft). With fetch=False nothing is downloaded and a Hub teacher is shown as
    hub://<repo>@<revision>/<subfolder>."""
    run = reg["runs"][name]
    phases, branch = seed_view(run, seed)
    ph = phases[phase - 1]
    config = config or ROOT / "configs" / reg["sizes"][run["size"]]
    flags = {k: flag_str(v) for k, v in ph["flags"].items()}

    out = phase_dir(save_root, name, seed, phase)
    pre: list[list[str]] = []
    load = None
    if phase > 1:
        prev_stop = phases[phase - 2]["flags"]["stop_at"]
        load = phase_dir(save_root, name, seed, phase - 1) / f"step{prev_stop}-unsharded"
    elif branch:
        b = branch
        load = phase_dir(save_root, b["run"], seed, b["phase"]) / f"step{b['step']}-unsharded"
        if b.get("graft"):
            # "-unsharded": the trainer tells an unsharded checkpoint from a sharded one by its name.
            grafted = save_root / name / f"seed{seed}" / "graft" / f"step{b['step']}-unsharded"
            sc = {
                k.split(".", 1)[1]: v
                for k, v in ph["flags"].items()
                if k.startswith("state_config.") and k.split(".", 1)[1] not in GRAFT_SKIP
            }
            pre.append(
                [
                    sys.executable,
                    str(GRAFT),
                    "--plain",
                    str(load),
                    "--out",
                    str(grafted),
                    "--sc",
                    json.dumps(sc, sort_keys=True),
                    "--seed",
                    str(seed),
                ]
            )
            load = grafted

    base = yaml.safe_load(config.read_text())
    args = {"run_name": f"{name}-seed{seed}-phase{phase}"}
    if base.get("wandb"):  # a config with `wandb: null` (configs/smoke.yaml) stays off W&B
        args["wandb.name"] = args["run_name"]
    args.update({"save_folder": str(out), "save_overwrite": "true", "seed": str(seed)})
    if ph["script"] == "lift":
        if run.get("teacher"):
            if teacher:
                args["state_config.teacher_model_name"] = teacher
            else:
                args.update(hub_teacher(reg["teachers"][run["teacher"]]["hub"], fetch))
        if run.get("codebook"):
            args["state_config.vsv_quant_codebook"] = str(ROOT / "codebooks" / run["codebook"])
    args.update(flags)
    if load is not None:
        args["load_path"] = str(load)
    args = apply_sets(args, list(sets))

    global_batch = int(args.get("global_train_batch_size") or base["global_train_batch_size"])
    micro = pick_microbatch(mb or ph["microbatch"], global_batch, gpus)
    args["device_train_microbatch_size"] = str(micro)
    if ph["script"] == "lift" and run.get("teacher"):
        args["state_config.teacher_topk_microbatch_size"] = str(micro)

    env = {k: flag_str(v) for k, v in (ph.get("env") or {}).items()}
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={gpus}", str(SCRIPTS[ph["script"]]), str(config)]
    cmd += [f"--{k}={v}" for k, v in args.items()]
    return {
        "cmd": cmd,
        "env": env,
        "pre": pre,
        "load": load,
        "final": out / f"step{args.get('stop_at')}-unsharded",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?")
    ap.add_argument("--list", action="store_true", help="list the runs")
    ap.add_argument("--phase", default="all", help="a phase number, or all (default)")
    ap.add_argument("--seed", type=int, help="default: every seed the paper trained, one after the other")
    ap.add_argument("--gpus", type=int, help="default: every visible GPU (8 with --dry-run)")
    ap.add_argument("--mb", type=int, help="per-GPU microbatch (default: the registry's)")
    ap.add_argument("--save-root", default="runs", help="default: ./runs")
    ap.add_argument("--teacher", help="a local teacher checkpoint, instead of downloading the registry's")
    ap.add_argument("--config", help="replace the base config (testing)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="replace a flag (testing)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing, download nothing")
    a = ap.parse_args()

    reg = load_registry()
    if a.list or not a.run:
        for name, r in reg["runs"].items():
            n = "/".join(sorted({str(len(seed_view(r, sd)[0])) for sd in r["seeds"]}))
            print(f"{name:48s} {r['size']:5s} {r['kind']:13s} phases={n:4s} seeds={r['seeds']}  {r['paper']}")
        return 0
    if a.run not in reg["runs"]:
        sys.exit(f"unknown run {a.run!r}; see --list")
    run = reg["runs"][a.run]
    seeds = [a.seed] if a.seed is not None else run["seeds"]
    gpus = a.gpus
    if gpus is None:
        if a.dry_run:
            gpus = 8
        else:
            import torch

            gpus = torch.cuda.device_count()
    save_root = Path(a.save_root).resolve()
    config = Path(a.config).resolve() if a.config else None
    if not a.dry_run and not os.environ.get("LIFT_DATA"):
        sys.exit("set LIFT_DATA to the data root (scripts/download_data.sh)")

    for seed in seeds:
        n_phases = len(seed_view(run, seed)[0])
        for phase in range(1, n_phases + 1) if a.phase == "all" else [int(a.phase)]:
            p = build_phase(
                reg,
                a.run,
                phase,
                seed,
                gpus,
                save_root,
                mb=a.mb,
                config=config,
                sets=a.set,
                teacher=a.teacher,
                fetch=not a.dry_run,
            )
            if a.dry_run:
                print(f"# {a.run} seed {seed} phase {phase}")
                for c in p["pre"]:
                    print(shlex.join(c))
                print(" ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(p["env"].items())), shlex.join(p["cmd"]))
                continue
            if p["final"].exists():
                print(f"{p['final']} exists: phase {phase} of seed {seed} is done")
                continue
            for c in p["pre"]:
                if not Path(c[c.index("--out") + 1], "model.pt").exists():
                    subprocess.run(c, check=True)
            if p["load"] is not None and not Path(p["load"]).exists():
                sys.exit(f"{p['load']} does not exist: run the phase or run it branches from first")
            cmd = resume_from_latest(p["cmd"], p["final"].parent)
            subprocess.run(resolve_torchrun(cmd), check=True, cwd=ROOT, env={**os.environ, **p["env"]})
    return 0


def resume_from_latest(cmd: list[str], out: Path) -> list[str]:
    """An interrupted phase continues from its latest unsharded checkpoint (trainer state included)."""
    latest = out / "latest-unsharded"
    if not latest.exists():
        return cmd
    print(f"resuming from {latest.resolve()}")
    return [c for c in cmd if not c.startswith("--load_path=")] + [f"--load_path={latest.resolve()}"]


def resolve_torchrun(cmd: list[str]) -> list[str]:
    """Use the torchrun of this Python's environment when none is on PATH (e.g. python run by full path)."""
    if cmd and cmd[0] == "torchrun" and shutil.which("torchrun") is None:
        return [str(Path(sys.executable).with_name("torchrun")), *cmd[1:]]
    return cmd


if __name__ == "__main__":
    raise SystemExit(main())
