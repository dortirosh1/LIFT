#!/usr/bin/env python
"""Graft a Transformer (plain OLMo) checkpoint into a LIFT checkpoint.

    python scripts/graft_plain_into_lift.py --plain <unsharded checkpoint> --out <dir> \
        --sc '{"state_source": "teacher_probs", "swiglu_fusion": true, ...}' [--seed 6198]

The transformer weights are the plain model's. The LIFT modules (the fusion layer and the initial and
dummy states) are initialized as a from-scratch LIFT run initializes them, from --seed. The output loads
with --load_path and continues the plain run: train.pt is copied, so the step and token counters and the
data order continue, and optim.pt keeps the plain parameters' Adam moments and gives the new parameters
zero moments at step 0, in the parameter groups a LIFT run puts them in. (--reset_optimizer_state would
instead restart the LR warmup.) scripts/launch.py runs this for the runs with `branch_from: {graft: true}`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

from olmo.config import TrainConfig
from olmo.state_vector_model import StateVectorConfig, StateVectorOLMo

NEW_PREFIXES = ("state_fusion.", "init_state", "dummy_state", "vsv_embedder.", "state_pred_head.")


def merge_optimizer(optim: dict, model: StateVectorOLMo, new: list[str]) -> dict:
    """Add zero Adam moments for the `new` parameters to a plain run's unsharded optim.pt.

    The unsharded optimizer state is keyed by parameter name (state[name] = {step, exp_avg, exp_avg_sq};
    each param group lists its names in "params" and, with the FSDP wrapper prefix, in "param_names"),
    and the restore maps by name, so adding entries is enough.
    """
    groups = optim["param_groups"]
    if not (len(groups) == 2 and groups[0]["weight_decay"] > 0 and groups[1]["weight_decay"] == 0.0):
        raise SystemExit(f"expected a decay and a no-decay param group, got {[g['weight_decay'] for g in groups]}")
    prefix = groups[0]["param_names"][0][: -len(groups[0]["params"][0])]
    if not all(pn == prefix + p for g in groups for pn, p in zip(g["param_names"], g["params"])):
        raise SystemExit("param_names are not params with one common prefix")
    decay, no_decay = set(groups[0]["params"]), set(groups[1]["params"])
    modules = dict(model.named_modules())
    state = model.state_dict()
    for k in new:
        module, _, param = k.rpartition(".")
        if param.endswith("weight") and isinstance(modules.get(module), torch.nn.Linear):
            decay.add(k)
        elif param in ("init_state", "dummy_state"):
            no_decay.add(k)
        else:
            raise SystemExit(f"no param-group rule for the new parameter {k}")
        t = state[k]
        optim["state"][k] = {
            "step": torch.tensor(0.0),
            "exp_avg": torch.zeros_like(t),
            "exp_avg_sq": torch.zeros_like(t),
        }
    for g, names in ((groups[0], sorted(decay)), (groups[1], sorted(no_decay))):
        g["params"] = list(names)
        g["param_names"] = [prefix + n for n in names]
    if set(optim["state"]) != set(state):
        raise SystemExit("the optimizer state does not cover every parameter")
    return optim


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--plain", required=True, help="an unsharded plain checkpoint (model.pt, config.yaml, train.pt)"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--sc", required=True, help="JSON: the state_config fields of the LIFT run")
    ap.add_argument("--seed", type=int, default=6198)
    args = ap.parse_args()
    plain, out = Path(args.plain), Path(args.out)
    for f in ("model.pt", "config.yaml", "train.pt"):
        if not (plain / f).exists():
            raise SystemExit(f"{plain / f} is missing")
    if (out / "model.pt").exists():
        raise SystemExit(f"refusing to overwrite {out / 'model.pt'}")

    model_config = TrainConfig.load(str(plain / "config.yaml"), validate_paths=False).model
    model_config.init_device = "cpu"
    sc = json.loads(args.sc)
    state_config = StateVectorConfig(teacher_model_name="", teacher_revision="", **sc)
    torch.manual_seed(args.seed)
    model = StateVectorOLMo(model_config, state_config, init_params=True)

    plain_sd = torch.load(plain / "model.pt", map_location="cpu")
    missing, unexpected = model.load_state_dict(plain_sd, strict=False)
    if unexpected:
        raise SystemExit(f"the plain checkpoint has keys the LIFT model lacks: {unexpected[:10]}")
    not_new = [k for k in missing if not k.startswith(NEW_PREFIXES)]
    if not_new:
        raise SystemExit(f"LIFT parameters missing from the plain checkpoint: {not_new[:10]}")
    if not missing:
        raise SystemExit("nothing to graft: is this already a LIFT checkpoint?")
    print(f"grafted {len(missing)} new tensors onto {len(plain_sd)} plain tensors")

    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    if (plain / "optim.pt").exists():
        optim = merge_optimizer(torch.load(plain / "optim.pt", map_location="cpu"), model, missing)
        torch.save(optim, out / "optim.pt")
    shutil.copy2(plain / "train.pt", out / "train.pt")
    shutil.copy2(plain / "config.yaml", out / "config.yaml")
    (out / "GRAFT.json").write_text(
        json.dumps({"plain": str(plain), "sc": sc, "seed": args.seed, "grafted": missing}, indent=2)
    )

    check = StateVectorOLMo(model_config, state_config, init_params=False)
    check.load_state_dict(torch.load(out / "model.pt", map_location="cpu"), strict=True)
    print(f"wrote {out} (model.pt, optim.pt, train.pt, config.yaml, GRAFT.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
