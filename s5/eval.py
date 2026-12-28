"""Accuracy of a saved S5 model at any composition length, by default beyond the training range (N <= 16).

    python s5/eval.py --model s5/results/lift-rnn_s0.pt

Writes <model>.long.json next to the checkpoint.
"""

import argparse
import json
from pathlib import Path

import gen
import torch
from train import accuracy, load


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="checkpoint (.pt) written by train.py")
    ap.add_argument("--lengths", type=int, nargs="+", default=[24, 32, 48, 64])
    ap.add_argument("--n", type=int, default=2000, help="examples per length")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", help="default: <model>.long.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load(args.model, max(args.lengths) + 7, device)
    result = {}
    for n in args.lengths:
        prompts, answers = gen.eval_set(n, args.n)
        ids, answers = torch.tensor(prompts, device=device), torch.tensor(answers, device=device)
        result[n] = accuracy(model, ids, answers, args.batch_size)
        print(f"N={n:3d}  accuracy {100 * result[n]:5.1f}%  ({len(prompts)} examples)", flush=True)
    out = Path(args.out) if args.out else Path(args.model).with_suffix(".long.json")
    out.write_text(json.dumps(dict(accuracy=result, n=args.n), indent=1))


if __name__ == "__main__":
    main()
