# LIFT: Latent Information Feedback Transformers

Official code for **"Pretraining Latent Information Feedback Transformers with Teacher Supervision"**
by Dor Tirosh, Ido Amos and Mor Geva.

**📄 [Paper](https://openreview.net/forum?id=gv7mtzOYrY) · 🤗 [Models](https://huggingface.co/dorti) · 𝕏 [Thread](https://x.com/TiroshDor/status/2115854588687552759)**

<a href="https://x.com/TiroshDor/status/2115854588687552759"><img src="assets/video_preview.jpg" alt="LIFT video: watch on X" width="720"></a>

## What is LIFT?

A Transformer moves information forward through attention, but the only path from its deep layers back to its
shallow ones is the sampled token: at most log₂|V| ≈ 17 bits per step. LIFT widens that path. With each token, it
also feeds back its next-token distribution (the top 1,024 probabilities) as a latent state, into its first layer.

<p align="center"><img src="assets/bottleneck.png" width="720" alt="The bottleneck: deep layers reach shallow layers only through the sampled token. LIFT also feeds back its next-token distribution."></p>

The architecture change is tiny: one fusion layer before the first block (+3% parameters at 1B). Fed-back states
would make training sequential, like an RNN, so LIFT teacher-forces them, like the tokens: a frozen off-the-shelf LM
makes the state labels in one forward pass, and LIFT trains on every position in parallel. The loss is next-token
cross-entropy plus λ·KL to the teacher's top-k distribution. At inference there is no teacher: LIFT feeds back its own
predictions.

We pretrain LIFT at 135M–1B, on up to ~100B tokens. A Transformer needs 2× the data to catch up, and the gap keeps
growing. At 1B, LIFT beats every baseline on language modeling and downstream tasks, at matched data and at matched
compute.

## Models

All models are on the Hugging Face Hub under [`dorti`](https://huggingface.co/dorti) (Apache-2.0).

| Model | Tokens | C4 PPL ↓ | Arith. BPB ↓ | MC acc. % | Gen. % | RC BPB ↓ |
|---|---|---|---|---|---|---|
| [LIFT-135M](https://huggingface.co/dorti/LIFT-135M) | 13.4B | 30.57 | 2.28 | 39.5 | 15.0 | 1.076 |
| [LIFT-350M](https://huggingface.co/dorti/LIFT-350M) | 34.9B | 23.82 | 2.13 | 44.6 | 23.8 | 0.921 |
| [LIFT-1B](https://huggingface.co/dorti/LIFT-1B) | 107.4B | 18.81 | 1.99 | 52.5 | 35.0 | 0.772 |

Numbers are from Table 1 of the paper (135M and 350M: mean over three seeds).

| Repository | Contents |
|---|---|
| [`dorti/LIFT-paper-models`](https://huggingface.co/dorti/LIFT-paper-models) | every other LIFT model in the paper (seeds, ablations, teacher variants) |
| [`dorti/LIFT-baselines`](https://huggingface.co/dorti/LIFT-baselines) | the Transformer and Distillation baselines, and our teachers |
| [`dorti/LIFT-training-checkpoints`](https://huggingface.co/dorti/LIFT-training-checkpoints) | full training state (model + optimizer) of the main runs, to resume or branch |

### Quickstart

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "dorti/LIFT-1B"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()

x = tok("The capital of France is", return_tensors="pt").to("cuda")
out = model.generate(**x, max_new_tokens=32, do_sample=False)  # LIFT feeds back its own states
print(tok.decode(out[0], skip_special_tokens=True))
```

## Using this repository

### Install

```bash
git clone https://github.com/dortirosh1/LIFT.git && cd LIFT
conda create -n lift python=3.11 -y && conda activate lift
pip install -e .
pip install psutil ninja packaging wheel             # flash-attn's build tools
pip install flash-attn==2.8.3 --no-build-isolation   # the 350M and 1B configs use FlashAttention

# Only for downstream evaluation. OLMES goes in with --no-deps: its own pins would replace this repository's olmo package
pip install -e ".[eval]"
pip install --no-deps "ai2-olmes @ git+https://github.com/allenai/olmes@5a51f502"
```

### Repository structure

```
olmo/        the library: OLMo with the LIFT model, trainer and losses
configs/     base configs per size, and runs.yaml: every run in the paper
scripts/     launch.py (start any paper run), data download, codebook fitting
evaluation/  perplexity, downstream benchmarks (OLMES), arithmetic
s5/          the S5 state-tracking experiment (Section 4)
lift_hf/     Hugging Face model code and the checkpoint converter
codebooks/   the 8-bit teacher codebooks used by the paper runs
data/        manifests of the training and validation files
```

### Evaluate a model

Every evaluation takes a Hub repo (`dorti/LIFT-1B`, or a folder of `dorti/LIFT-paper-models` and
`dorti/LIFT-baselines` such as `dorti/LIFT-baselines/1B/transformer-token-matched`) or a local checkpoint.
LIFT models are scored on their own states (`own`, the paper's numbers), without states (`none`), or on the
teacher's states (`teacher`; the teacher and its codebook are found automatically).

```bash
# C4 perplexity
python evaluation/ppl.py --model dorti/LIFT-1B --mode own none teacher
python evaluation/ppl.py --model dorti/LIFT-baselines/1B/transformer-token-matched

# Downstream benchmarks: the MC, Gen. and RC BPB columns of Table 1
python evaluation/downstream/run.py --model dorti/LIFT-1B --suite paper

# Arithmetic BPB
python evaluation/arithmetic/run.py --model dorti/LIFT-1B
```

### Pretrain a paper model

Every training run of the paper has a name in [`configs/runs.yaml`](configs/runs.yaml):
`python scripts/launch.py --list` shows them, `--dry-run` prints the exact commands. Here is LIFT-135M from
scratch on one 8-GPU node:

```bash
# 1. Data: AI2's pre-tokenized OLMo 2 corpus (~330 GB for 135M, ~1.6 TB for 350M and 1B)
export LIFT_DATA=/path/to/data
bash scripts/download_data.sh 135m

# 2. Train. The teacher (here our 135M Transformer trained on 29.6B tokens) is downloaded from the Hub first.
#    Phase 1: 90% of the tokens, on the teacher's states.
#    Phase 2: the last 10%, the learning-rate anneal, where LIFT learns to feed back its own states.
python scripts/launch.py lift-135m --phase 1
python scripts/launch.py lift-135m --phase 2

# 3. Evaluate the final checkpoint
python evaluation/ppl.py --model runs/lift-135m/seed6198/phase2/latest-unsharded --mode own none
```

Runs log to W&B (project `lift`); `WANDB_MODE=offline` keeps the logs local.
Rerunning the command of an interrupted phase resumes it from its latest checkpoint.
`--gpus` and `--mb` adapt a run to your hardware; the global batch stays fixed. `--seed 6199` and `--seed 6200`
give the seed replicates. `--teacher PATH` uses a teacher you trained yourself (e.g. `launch.py teacher-135m-29.6b`).
To continue from our checkpoints instead, see
[`dorti/LIFT-training-checkpoints`](https://huggingface.co/dorti/LIFT-training-checkpoints).

### Baselines and ablations

| Paper | Runs |
|---|---|
| Table 1 | `lift-{135m,350m,1b}`, `transformer-{135m,350m,1b}`, `transformer-{size}-compute-matched`, `distill-{size}` |
| Teachers | `teacher-135m-29.6b`, `teacher-350m-38.4b`, `teacher-350m-77.8b`, `teacher-1b-111.8b`, `teacher-1b-222.2b` |
| Training past the teacher's budget | `lift-135m-29.6b`, `lift-135m-43b`, and the matching `transformer-*` and `distill-*` runs |
| Teacher ablations | `ablation-teacher-input-only-135m`, `ablation-no-teacher-*`, `distill-full-vocab-135m`, `distill-135m-temperature1` |
| State width | `ablation-k{1,16,128,2048}-135m` |
| Training phases | `ablation-adaptation-only-{135m,1b}`, `ablation-no-adaptation-1b`, `ablation-adaptation-5pct-1b`, `ablation-adaptation-4pass-135m` |
| Teacher strength | `lift-135m-teacher-*`, `lift-350m-teacher-*`, `lift-1b-teacher-*`, `distill-135m-teacher-350m-38.4b` |
| Parameter-matched Transformer | `transformer-135m-param-matched*` |

The `paper:` field of each run in `configs/runs.yaml` gives its table in the paper.

### S5 state tracking

```bash
bash s5/run_paper.sh     # all arms, 3 seeds, one GPU each (tiny models)
python s5/plot.py        # Figure 2
```

## Citation

```bibtex
@inproceedings{tirosh2027lift,
  title     = {Pretraining Latent Information Feedback Transformers with Teacher Supervision},
  author    = {Tirosh, Dor and Amos, Ido and Geva, Mor},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=gv7mtzOYrY}
}
```

## License

Apache-2.0. Built on [OLMo](https://github.com/allenai/OLMo) by AI2 (Apache-2.0); see [NOTICE](NOTICE).
