"""The S5 permutation-composition task.

An example of length N is an initial state s_0 (one of the 120 elements of S5) and N permutations a_1..a_N,
each drawn from 12 fixed generators. The answer is s_N, where s_i = a_i o s_{i-1}. Every element is one token:

    [BOS, s_0, a_1, ..., a_N, EQ]  ->  s_N

so all examples of one length have the same number of tokens (N + 3) and the answer is one prediction, at EQ.
"""

import itertools
import random

import torch

# Token ids. 0..119 are the elements of S5, OP_BASE + j is the j-th generator. The other ids are never used;
# the vocabulary size is fixed because it sets the shape of the embeddings.
PAD, BOS, EOS, EQ = 1000, 1001, 1002, 1003
OP_BASE = 1017
VOCAB_SIZE = 1047

PERMS = list(itertools.permutations(range(5)))  # element id -> permutation; id 0 is the identity
PERM_INDEX = {p: i for i, p in enumerate(PERMS)}
N_PERM = len(PERMS)
CHANCE = 1 / N_PERM

# 12 generators. The first two, a transposition and a 5-cycle, already generate all of S5.
GENERATORS = [
    (1, 0, 2, 3, 4),
    (1, 2, 3, 4, 0),
    (3, 2, 1, 4, 0),
    (0, 3, 2, 1, 4),
    (1, 2, 4, 3, 0),
    (4, 2, 3, 1, 0),
    (0, 2, 4, 3, 1),
    (4, 0, 1, 3, 2),
    (0, 4, 1, 3, 2),
    (2, 3, 4, 0, 1),
    (4, 2, 0, 3, 1),
    (4, 0, 2, 3, 1),
]


def compose(g: tuple, x: tuple) -> tuple:
    """(g o x)(i) = g[x[i]]."""
    return tuple(g[x[i]] for i in range(5))


# COMPOSE[j][x] = id of GENERATORS[j] o PERMS[x]
COMPOSE = [[PERM_INDEX[compose(g, x)] for x in PERMS] for g in GENERATORS]


def sample(n: int, rng: random.Random) -> tuple[tuple, int]:
    """One example of length n: (prompt tokens, answer)."""
    x = rng.randrange(N_PERM)
    ids = [BOS, x]
    for _ in range(n):
        j = rng.randrange(len(GENERATORS))
        ids.append(OP_BASE + j)
        x = COMPOSE[j][x]
    ids.append(EQ)
    return tuple(ids), x


def eval_set(n: int, size: int = 2000) -> tuple[list[tuple], list[int]]:
    """The held-out set of length n: `size` distinct examples, the same for every model and seed.

    Short lengths have few distinct examples (1,440 at n=1), so at most 10% of them are held out.
    """
    n_distinct = N_PERM * len(GENERATORS) ** n
    size = max(min(size, n_distinct // 10), min(size, 200))
    rng = random.Random(777_000 + n)
    examples: dict[tuple, int] = {}
    while len(examples) < size:
        ids, answer = sample(n, rng)
        examples.setdefault(ids, answer)
    return list(examples), list(examples.values())


class TrainStream:
    """Fresh training batches: one length per batch, drawn uniformly, skipping every held-out example."""

    def __init__(self, lengths: list[int], seed: int, exclude: set[tuple]):
        self.lengths, self.exclude = lengths, exclude
        self.rng = random.Random(31 * seed + 7 * len(lengths))

    def batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.lengths[self.rng.randrange(len(self.lengths))]
        ids, answers = [], []
        while len(ids) < batch_size:
            x, y = sample(n, self.rng)
            if x not in self.exclude:
                ids.append(x)
                answers.append(y)
        return torch.tensor(ids), torch.tensor(answers)


def intermediate_states(ids: torch.Tensor) -> torch.Tensor:
    """The running composition known at each prompt position, (B, T): s_i once a_i has been read, s_N at EQ.

    BOS has no running value and gets PAD: at inference, position 1 is fed the state predicted at BOS, so the
    prediction there needs a fixed target too.
    """
    table = torch.tensor(COMPOSE, device=ids.device)
    out = torch.full_like(ids, PAD)
    x = out[:, 1] = ids[:, 1]
    for p in range(2, ids.size(1) - 1):
        x = out[:, p] = table[ids[:, p] - OP_BASE, x]
    out[:, -1] = x
    return out
