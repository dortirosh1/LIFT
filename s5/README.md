# S5 state tracking (paper Section 4, Figure 2)

The model reads an initial permutation of five elements and `N` more permutations, and predicts their composition.
This needs one sequential step per input token, so a Transformer of fixed depth fails once `N` grows. All models here
have two layers, `d_model` 256 and about 2M parameters, and train on `N` up to 16.

| Name | Model |
|---|---|
| `transformer`, `transformer-x8` | a Transformer trained for 5,000 / 40,000 steps, with a loss on every intermediate composition |
| `lift-rnn` | LIFT trained sequentially on its own states for 40,000 steps, with backpropagation through all positions |
| `lift_teacher-transformer-x8` | LIFT trained in parallel for 5,000 steps on the states of `transformer-x8` |
| `lift_teacher-lift-rnn` | the same, on the states of `lift-rnn` |

The two `lift_teacher-*` models use their own states instead of the teacher's for the last 10% of the steps.

## Run

From the repository root, with the package installed:

```bash
bash s5/run_paper.sh          # every model, seeds 0-2, one GPU, then the figure
SEEDS=0 bash s5/run_paper.sh  # one seed; run the seeds as separate jobs to parallelize
python s5/plot.py             # redraw Figure 2 from s5/results/
```

On an L40S, one seed takes about 45 minutes: 30 for `lift-rnn`, 7 for `transformer-x8`, and a few for each of the
others. Training needs about 5 GB of GPU memory. Finished models are skipped on restart.

A single model:

```bash
python s5/train.py --model transformer --steps 40000 --seed 0 --out s5/results/transformer-x8_s0
python s5/train.py --model lift --teacher s5/results/transformer-x8_s0.pt --seed 0 \
    --out s5/results/lift_teacher-transformer-x8_s0
python s5/eval.py --model s5/results/lift_teacher-transformer-x8_s0.pt   # N = 24, 32, 48, 64
```

## Expected accuracy

Percent, mean over three seeds. Chance is 0.8. Each length has up to 2,000 held-out sequences.

| Model | N=6 | N=8 | N=12 | N=16 | N=24 | N=32 | N=64 |
|---|---|---|---|---|---|---|---|
| Transformer | 22.1 | 3.3 | 1.1 | 0.9 | 0.8 | 0.8 | 0.7 |
| Transformer x8 | 100 | 72.4 | 2.8 | 1.0 | 0.9 | 0.8 | 0.8 |
| LIFT (Transformer x8 teacher) | 100 | 100 | 99.9 | 49.8 | 1.3 | 0.9 | 0.8 |
| LIFT-RNN | 100 | 100 | 100 | 100 | 73.2 | 4.1 | 0.6 |
| LIFT (LIFT-RNN teacher) | 100 | 100 | 100 | 100 | 99.6 | 95.8 | 65.4 |

Accuracy at the edge of what a model solves varies between runs: at `N=16` for LIFT with the Transformer x8 teacher,
and beyond `N=16` for LIFT-RNN and its student. A run is reproducible bit for bit on the same GPU model, but not across
GPU models, where the same seed gives the same accuracy on the lengths a model solves and can differ widely beyond them.

## Files

`gen.py` the task, `train.py` models, losses and training, `eval.py` accuracy at longer lengths, `plot.py` the
figure, `run_paper.sh` the exact commands of the paper.
