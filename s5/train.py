"""Train a tiny two-layer model on S5 permutation composition (paper Section 4).

Models (--model):

    transformer  A plain Transformer. Loss: cross-entropy on the answer, plus cross-entropy of every earlier
                 position on the running composition s_i.
    lift-rnn     LIFT trained sequentially on its own states, backpropagating through all positions.
                 Loss: cross-entropy on the answer only. No teacher.
    lift         LIFT trained in parallel on the states of a frozen teacher (--teacher, a checkpoint of one of the
                 models above). Loss: cross-entropy on the answer, plus KL to the teacher's distribution at every
                 earlier position. For the last --own-states-frac of the steps it is fed its own states instead,
                 with no gradient through them and the same losses.

At inference every LIFT model is fed its own states, one position at a time. Writes <out>.json (training log and
accuracy at the training lengths) and <out>.pt (weights).
"""

import argparse
import json
import math
import time
from pathlib import Path

import gen
import torch
import torch.nn.functional as F

from olmo.config import ModelConfig
from olmo.model import OLMo
from olmo.state_vector_model import StateVectorConfig, StateVectorOLMo

MODELS = ("transformer", "lift-rnn", "lift")
TRAIN_LENGTHS = [1, 2, 3, 4, 6, 8, 12, 16]
TOP_K = 256  # tokens kept in the fed-back distribution
EVAL_BATCH = 512


def build(name: str, n_layers: int, d_model: int, max_len: int) -> OLMo:
    config = ModelConfig(
        d_model=d_model,
        n_heads=4,
        n_layers=n_layers,
        mlp_ratio=4,
        weight_tying=False,
        alibi=False,
        rope=True,
        rope_theta=10000,
        flash_attention=False,
        attention_dropout=0.0,
        residual_dropout=0.0,
        embedding_dropout=0.0,
        include_bias=False,
        block_type="sequential",
        layer_norm_type="rms",
        layer_norm_with_affine=True,
        layer_norm_eps=1e-6,
        bias_for_layer_norm=False,
        attention_layer_norm=True,
        attention_layer_norm_with_affine=True,
        norm_after=True,
        activation_type="swiglu",
        max_sequence_length=max_len,
        vocab_size=gen.VOCAB_SIZE,
        embedding_size=1152,  # the vocabulary padded to a multiple of 128
        eos_token_id=gen.EOS,
        pad_token_id=gen.PAD,
        init_device="cpu",
        init_fn="normal",
        init_std=0.02,
        init_cutoff_factor=3,
    )
    if name == "transformer":
        return OLMo(config, init_params=True)
    state_config = StateVectorConfig(
        state_source="teacher_probs",
        vsv_embedding_mode="wte",
        vsv_top_k=TOP_K,
        vsv_temperature=1.0,
    )
    return StateVectorOLMo(config, state_config, init_params=True)


def load(path: str, max_len: int, device: str) -> tuple[OLMo, dict]:
    """A saved model and its training arguments. RoPE has no length-shaped weights, so any max_len works."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    args = ckpt["args"]
    model = build(args["model"], args["n_layers"], args["d_model"], max_len)
    model.load_state_dict(ckpt["weights"])
    return model.to(device).eval().requires_grad_(False), args


def sequential_logits(model, ids: torch.Tensor, backprop_states: bool = False) -> torch.Tensor:
    """LIFT on its own states, as at inference: position t is fed the distribution predicted at t-1.

    Position 0 is fed the learned initial state, which always gets a gradient.
    """
    state = model.init_state.view(1, 1, -1).expand(ids.size(0), 1, -1).clone()
    cache, logits = None, []
    for t in range(ids.size(1)):
        if t > 0 and not backprop_states:
            state = state.detach()
        out = model(ids[:, t : t + 1], input_states=state, past_key_values=cache, use_cache=True)
        logits.append(out.logits)
        state = model.vsv_state_from_logits(out.logits)
        cache = out.attn_key_values
    return torch.cat(logits, dim=1)


def parallel_logits(model, ids: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    """LIFT on the teacher's states, in one parallel pass: position t is fed the teacher's distribution at t-1."""
    states = model.vsv_state_from_logits(teacher_logits)
    return model(ids, input_states=model._prepare_input_states_from_targets(states)).logits


def inference_logits(model, ids: torch.Tensor) -> torch.Tensor:
    if isinstance(model, StateVectorOLMo):
        return sequential_logits(model, ids)
    return model(ids).logits


@torch.no_grad()
def accuracy(model, ids: torch.Tensor, answers: torch.Tensor, batch_size: int = EVAL_BATCH) -> float:
    training = model.training
    model.eval()
    hits = 0
    for x, y in zip(ids.split(batch_size), answers.split(batch_size)):
        hits += int((inference_logits(model, x)[:, -1].argmax(-1) == y).sum())
    model.train(training)
    return hits / len(ids)


def compute_loss(name: str, logits: torch.Tensor, answers, ids, teacher_logits) -> dict[str, torch.Tensor]:
    """The loss terms, summed with weight 1. The answer is predicted at the last position."""
    parts = {"answer": F.cross_entropy(logits[:, -1].float(), answers)}
    earlier = logits[:, :-1].float()
    if name == "transformer":
        targets = gen.intermediate_states(ids)[:, :-1]
        parts["states"] = F.cross_entropy(earlier.reshape(-1, earlier.size(-1)), targets.reshape(-1))
    elif name == "lift":
        # Cross-entropy to the teacher's distribution: the KL up to the teacher's entropy, a constant.
        p = F.softmax(teacher_logits[:, :-1].float(), dim=-1)
        parts["kl"] = -(p * F.log_softmax(earlier, dim=-1)).sum(-1).mean()
    return parts


def lr_multiplier(step: int, warmup: int, steps: int) -> float:
    """Linear warmup, then cosine decay to 1% of the peak."""
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, steps - warmup))
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--teacher", help="lift: checkpoint (.pt) of the teacher")
    ap.add_argument("--own-states-frac", type=float, default=0.1, help="lift: last fraction fed its own states")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-quick", type=int, default=400, help="examples per length in the evals during training")
    args = ap.parse_args()
    if (args.model == "lift") != bool(args.teacher):
        ap.error("--teacher is required by --model lift, and used only by it")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    evals, held_out = {}, set()
    for n in TRAIN_LENGTHS:
        prompts, answers = gen.eval_set(n)
        evals[n] = (torch.tensor(prompts, device=device), torch.tensor(answers, device=device))
        held_out.update(prompts)
    max_len = max(TRAIN_LENGTHS) + 11

    torch.manual_seed(1_000_003 * args.seed + 17 * args.n_layers + 7 * len(TRAIN_LENGTHS))
    # The data depends on the seed only, so every model at one seed sees the same batches in the same order.
    stream = gen.TrainStream(TRAIN_LENGTHS, args.seed, held_out)
    model = build(args.model, args.n_layers, args.d_model, max_len).to(device)
    teacher = load(args.teacher, max_len, device)[0] if args.teacher else None

    matrices = [p for p in model.parameters() if p.dim() >= 2]
    others = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": matrices, "weight_decay": args.weight_decay}, {"params": others, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_multiplier(s, args.warmup, args.steps))
    own_states_from = args.steps - round(args.steps * args.own_states_frac)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log, start = [], time.time()
    model.train()
    for step in range(1, args.steps + 1):
        ids, answers = (x.to(device) for x in stream.batch(args.batch_size))
        teacher_logits = None
        if args.model == "transformer":
            logits = model(ids).logits
        elif args.model == "lift-rnn":
            logits = sequential_logits(model, ids, backprop_states=True)
        else:
            # A LIFT teacher computes its states sequentially, as at inference; a Transformer in one pass.
            with torch.no_grad():
                teacher_logits = inference_logits(teacher, ids)
            if step <= own_states_from:
                logits = parallel_logits(model, ids, teacher_logits)
            else:
                logits = sequential_logits(model, ids)
        parts = compute_loss(args.model, logits, answers, ids, teacher_logits)
        loss = sum(parts.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % args.eval_every == 0:
            acc = {n: accuracy(model, x[: args.eval_quick], y[: args.eval_quick]) for n, (x, y) in evals.items()}
            log.append(
                dict(step=step, loss=loss.item(), parts={k: v.item() for k, v in parts.items()}, accuracy=acc)
            )
            shown = " ".join(f"N{n}={100 * a:.0f}" for n, a in acc.items())
            print(
                f"step {step}/{args.steps} loss {loss.item():.4f} | {shown} | {time.time() - start:.0f}s",
                flush=True,
            )

    final = {n: accuracy(model, x, y) for n, (x, y) in evals.items()}
    torch.save(dict(weights=model.state_dict(), args=vars(args)), f"{out}.pt")
    Path(f"{out}.json").write_text(json.dumps(dict(args=vars(args), log=log, accuracy=final), indent=1))
    print("accuracy: " + " ".join(f"N{n}={100 * a:.1f}" for n, a in final.items()))


if __name__ == "__main__":
    main()
