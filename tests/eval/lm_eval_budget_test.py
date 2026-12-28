"""
The LM eval budget must score the *same* set of validation sequences at every world size.

If `subset_num_batches` were applied per rank, a run moved from 1 GPU to 2 would silently double
the number of sequences behind its perplexity, and the metric would move with no change in the
model. These tests pin that the scored set is world-size invariant.
"""

import math

import pytest
from torch.utils.data import DistributedSampler

from olmo.eval import instances_per_batch, lm_eval_budget

# A realistic shape: 971 c4 + 243 wikitext sequences of 1024 tokens, scored 50 batches x 4 at a
# time, shuffled with the run seed.
DATASET_LEN = 1214
SUBSET_NUM_BATCHES = 50
BATCH_SIZE = 4
SEED = 6198
GLOBAL_INSTANCES = SUBSET_NUM_BATCHES * BATCH_SIZE  # 200

WORLD_SIZES = list(range(1, 9))


def loader_len(world_size: int) -> int:
    """Batches per rank, matching DataLoader(sampler=DistributedSampler(...), batch_size=BATCH_SIZE)."""
    return math.ceil((DATASET_LEN // world_size) / BATCH_SIZE)


def scored_indices(world_size: int) -> list:
    """The dataset indices actually folded into the metric, across all ranks."""
    scored = []
    for rank in range(world_size):
        sampler = DistributedSampler(
            range(DATASET_LEN),  # type: ignore[arg-type]
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=SEED,
            drop_last=True,
        )
        shard = list(sampler)
        _, max_instances = lm_eval_budget(SUBSET_NUM_BATCHES, BATCH_SIZE, world_size, rank, loader_len(world_size))
        assert max_instances is not None
        scored.extend(shard[:max_instances])
    return sorted(scored)


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_scored_instance_set_is_identical_at_every_world_size(world_size):
    """Same sequences on 1..8 GPUs, not merely the same count."""
    assert scored_indices(world_size) == scored_indices(1)


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_ranks_together_score_exactly_the_global_budget(world_size):
    instances = []
    for rank in range(world_size):
        _, max_instances = lm_eval_budget(SUBSET_NUM_BATCHES, BATCH_SIZE, world_size, rank, loader_len(world_size))
        assert max_instances is not None
        instances.append(max_instances)
    assert sum(instances) == GLOBAL_INSTANCES


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_batch_count_is_uniform_across_ranks(world_size):
    """Ranks call barrier() once per batch, so an uneven batch count would deadlock the eval."""
    counts = {
        lm_eval_budget(SUBSET_NUM_BATCHES, BATCH_SIZE, world_size, rank, loader_len(world_size))[0]
        for rank in range(world_size)
    }
    assert len(counts) == 1


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_every_rank_can_supply_its_instance_budget(world_size):
    """A rank must not be asked for more instances than the batches it iterates can hold."""
    num_batches, max_instances = lm_eval_budget(
        SUBSET_NUM_BATCHES, BATCH_SIZE, world_size, 0, loader_len(world_size)
    )
    assert max_instances is not None
    assert max_instances <= num_batches * BATCH_SIZE


def test_single_gpu_is_unchanged_from_the_legacy_per_rank_behaviour():
    """On one GPU the global budget equals the per-rank budget."""
    assert lm_eval_budget(SUBSET_NUM_BATCHES, BATCH_SIZE, 1, 0, loader_len(1)) == (
        SUBSET_NUM_BATCHES,
        GLOBAL_INSTANCES,
    )


@pytest.mark.parametrize("sentinel", [-1, 0, None])
@pytest.mark.parametrize("world_size", [1, 3, 8])
def test_no_cap_sweeps_the_whole_shard_with_no_instance_limit(sentinel, world_size):
    """`-1` means 'evaluate everything' -- already world-size invariant, and must stay untouched."""
    assert lm_eval_budget(sentinel, BATCH_SIZE, world_size, 0, loader_len(world_size)) == (
        loader_len(world_size),
        None,
    )


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_batch_trimming_delivers_exactly_the_rank_budget(world_size):
    """The remainder that makes ranks uneven is absorbed by trimming the last batch."""
    for rank in range(world_size):
        num_batches, max_instances = lm_eval_budget(
            SUBSET_NUM_BATCHES, BATCH_SIZE, world_size, rank, loader_len(world_size)
        )
        takes = instances_per_batch(num_batches, BATCH_SIZE, max_instances)
        assert len(takes) == num_batches
        assert sum(takes) == max_instances
        assert all(0 <= take <= BATCH_SIZE for take in takes)


def test_batch_trimming_only_ever_trims_the_tail():
    """Every batch is scored whole until the budget runs out — no gaps in the middle."""
    takes = instances_per_batch(17, 4, 67)
    assert takes == [4] * 16 + [3]


def test_uncapped_batches_are_all_scored_whole():
    assert instances_per_batch(3, 4, None) == [4, 4, 4]


def test_budget_larger_than_the_dataset_is_clamped_to_what_exists():
    num_batches, max_instances = lm_eval_budget(10_000, BATCH_SIZE, 1, 0, loader_len(1))
    assert num_batches == loader_len(1)
    assert max_instances == num_batches * BATCH_SIZE
