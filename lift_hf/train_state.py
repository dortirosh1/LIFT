"""OLMo trainer state (`train.pt`) <-> JSON, so a public checkpoint ships no file that needs an unsafe pickle load.

`model.pt` and `optim.pt` are plain tensor dicts and load with `torch.load(..., weights_only=True)`. `train.pt`
also holds the Python and NumPy RNG states, which `weights_only=True` refuses. This module writes those, and the
step and token counters, as `train_state.json`, and rebuilds an identical `train.pt` from it:

    python -m lift_hf.train_state restore <checkpoint dir>     # train_state.json -> train.pt

After restoring, the directory is an ordinary OLMo unsharded checkpoint: pass it to the trainer's --load_path.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch


def _enc(v):
    """Paths (the trainer keeps its checkpoint lists as Path objects) are tagged so they come back as Paths."""
    if isinstance(v, Path):
        return {"__path__": str(v)}
    if isinstance(v, (list, tuple)):
        return [_enc(x) for x in v]
    return v


def _dec(v):
    if isinstance(v, dict) and set(v) == {"__path__"}:
        return Path(v["__path__"])
    if isinstance(v, list):
        return [_dec(x) for x in v]
    return v


def to_json(state: dict) -> dict:
    rng = state["rng"]
    py = rng["python"]
    npy = rng["numpy"]
    out = {k: _enc(v) for k, v in state.items() if k != "rng"}
    out["rng"] = {
        "python": [py[0], list(py[1]), py[2]],
        "numpy": [npy[0], npy[1].tolist(), int(npy[2]), int(npy[3]), float(npy[4])],
        "torch": rng["torch"].tolist(),
        "cuda": None if rng.get("cuda") is None else rng["cuda"].tolist(),
        "mps": None if rng.get("mps") is None else rng["mps"].tolist(),
    }
    return out


def from_json(obj: dict) -> dict:
    r = obj["rng"]
    state = {k: _dec(v) for k, v in obj.items() if k != "rng"}
    state["rng"] = {
        "python": (r["python"][0], tuple(r["python"][1]), r["python"][2]),
        "numpy": (
            r["numpy"][0],
            np.array(r["numpy"][1], dtype=np.uint32),
            r["numpy"][2],
            r["numpy"][3],
            r["numpy"][4],
        ),
        "torch": torch.tensor(r["torch"], dtype=torch.uint8),
        "cuda": None if r["cuda"] is None else torch.tensor(r["cuda"], dtype=torch.uint8),
        "mps": None if r["mps"] is None else torch.tensor(r["mps"], dtype=torch.uint8),
    }
    return state


def same(a, b) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return (
            isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and a.dtype == b.dtype
            and torch.equal(a, b)
        )
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (
            isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
        )
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b and type(a) is type(b)


def export(train_pt: Path, out_json: Path) -> None:
    """train.pt -> train_state.json, verified: rebuilding from the JSON must give an identical object."""
    state = torch.load(train_pt, map_location="cpu", weights_only=False)
    obj = to_json(state)
    out_json.write_text(json.dumps(obj) + "\n")
    if not same(from_json(json.loads(out_json.read_text())), state):
        raise SystemExit(f"round trip of {train_pt} is not exact")


def restore(ckpt_dir: Path) -> None:
    state = from_json(json.loads((ckpt_dir / "train_state.json").read_text()))
    torch.save(state, ckpt_dir / "train.pt")
    print(f"wrote {ckpt_dir / 'train.pt'} (global_step {state['global_step']})")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("restore", "export"):
        raise SystemExit("usage: python -m lift_hf.train_state restore <dir>  |  export <train.pt>")
    if sys.argv[1] == "restore":
        restore(Path(sys.argv[2]))
    else:
        export(Path(sys.argv[2]), Path(sys.argv[2]).with_name("train_state.json"))
