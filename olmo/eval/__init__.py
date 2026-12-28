import math
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader, DistributedSampler
from torchmetrics import MeanMetric, Metric

from ..config import EvaluatorConfig, EvaluatorType, TrainConfig
from ..exceptions import OLMoConfigurationError
from ..tokenizer import Tokenizer
from ..torch_util import get_global_rank, get_world_size
from .downstream import ICLMetric, label_to_task_map
from .evaluator import Evaluator

__all__ = [
    "Evaluator",
    "ICLMetric",
    "label_to_task_map",
    "build_downstream_evaluator",
    "build_evaluator",
    "build_evaluators",
    "instances_per_batch",
    "lm_eval_budget",
]


def instances_per_batch(num_batches: int, batch_size: int, max_instances: Optional[int]) -> List[int]:
    """
    How many instances of each batch count toward the metric, given this rank's instance budget.

    Batches are scored whole until the budget runs out, so only the tail batch is ever trimmed.
    Every rank still *iterates* ``num_batches`` batches — that keeps the per-batch ``barrier()``
    calls matched across ranks — and the at-most-one partly-discarded batch is what absorbs a
    budget that does not divide evenly. ``max_instances=None`` means no cap.
    """
    if max_instances is None:
        return [batch_size] * num_batches

    takes = []
    remaining = max_instances
    for _ in range(num_batches):
        take = min(batch_size, remaining)
        takes.append(take)
        remaining -= take
    return takes


def lm_eval_budget(
    subset_num_batches: Optional[int],
    batch_size: int,
    world_size: int,
    rank: int,
    loader_len: int,
) -> Tuple[int, Optional[int]]:
    """
    Split a *global* LM-eval budget across ranks so the scored sequences do not depend on GPU count.

    ``subset_num_batches`` means ``subset_num_batches * batch_size`` sequences in total, however many
    ranks share the work, so a checkpoint gets the same score on any number of GPUs. A per-rank count
    would instead make the scored set grow with the world size.

    ``DistributedSampler`` hands rank ``r`` the interleaved shard ``perm[r::world_size]``, whose
    ``j``-th instance is ``perm[r + j*world_size]``. That instance belongs to the global prefix
    ``perm[:budget]`` exactly when ``r + j*world_size < budget`` — i.e. it is the first
    ``ceil((budget - r) / world_size)`` instances of the shard, and those counts sum to ``budget``
    for *any* world size. No divisibility is required.

    Returns ``(num_batches, max_instances)``: how many batches this rank iterates, and how many of
    the instances it sees count toward the metric. ``num_batches`` deliberately does not depend on
    ``rank`` — ranks call ``barrier()`` once per batch, so an uneven count would deadlock the eval;
    the per-rank remainder is absorbed by trimming the last batch instead. ``max_instances`` is
    ``None`` when there is no cap, meaning "sweep the whole shard" (already world-size invariant).
    """
    if subset_num_batches is None or subset_num_batches <= 0:
        return loader_len, None

    budget = subset_num_batches * batch_size
    num_batches = min(loader_len, math.ceil(math.ceil(budget / world_size) / batch_size))
    max_instances = max(0, math.ceil((budget - rank) / world_size))
    return num_batches, min(max_instances, num_batches * batch_size)


def build_downstream_evaluator(
    train_config: TrainConfig,
    eval_cfg: EvaluatorConfig,
    tokenizer: Tokenizer,
    device: torch.device,
    is_unit_test=False,
) -> Evaluator:
    task_kwargs = {}
    task_class = label_to_task_map[eval_cfg.label]
    if isinstance(task_class, tuple):
        task_class, task_kwargs = task_class
    ds_eval_dataset = task_class(tokenizer=tokenizer, **task_kwargs)  # type: ignore
    data_config = eval_cfg.data
    if is_unit_test:
        ds_eval_sampler = None
    else:
        ds_eval_sampler = DistributedSampler(
            ds_eval_dataset,
            drop_last=data_config.drop_last,
            shuffle=False,
            num_replicas=get_world_size(),
            rank=get_global_rank(),
            seed=train_config.seed,
        )
    ds_eval_dataloader = DataLoader(
        ds_eval_dataset,
        batch_size=eval_cfg.device_eval_batch_size or train_config.device_eval_batch_size,
        collate_fn=ds_eval_dataset.collate_fn,
        num_workers=data_config.num_workers,
        sampler=ds_eval_sampler,
        pin_memory=data_config.pin_memory,
        prefetch_factor=data_config.prefetch_factor,
        persistent_workers=data_config.persistent_workers,
        timeout=data_config.timeout,
    )
    metric = ICLMetric(metric_type=ds_eval_dataset.metric_type)

    evaluator = Evaluator(
        label=eval_cfg.label,
        type=eval_cfg.type,
        eval_loader=ds_eval_dataloader,
        eval_metric=metric.to(device),
        subset_num_batches=eval_cfg.subset_num_batches,
    )
    return evaluator


def build_evaluator(
    train_config: TrainConfig, eval_config: EvaluatorConfig, tokenizer: Tokenizer, device: torch.device
) -> Evaluator:
    from ..data import build_eval_dataloader

    if eval_config.type == EvaluatorType.downstream:
        # Downstream evaluation.
        return build_downstream_evaluator(train_config, eval_config, tokenizer, device)
    elif eval_config.type == EvaluatorType.lm:
        # Language modeling evaluation.
        eval_loader = build_eval_dataloader(
            train_config,
            eval_config.data,
            eval_config.device_eval_batch_size or train_config.device_eval_batch_size,
        )

        def make_metric():
            return MeanMetric(nan_strategy="error").to(device)

        eval_metric: Union[Metric, Dict[str, Metric]]
        if eval_config.data.paths:
            eval_metric = make_metric()
        elif eval_config.data.datasets:
            eval_metric = {label: make_metric() for label in eval_config.data.datasets.keys()}
        else:
            raise OLMoConfigurationError("One of DataConfig.paths or DataConfig.datasets is required")

        return Evaluator(
            label=eval_config.label,
            type=eval_config.type,
            eval_loader=eval_loader,
            eval_metric=eval_metric,
            subset_num_batches=eval_config.subset_num_batches,
        )
    else:
        raise ValueError(f"Unexpected evaluator type '{eval_config.type}'")


def build_evaluators(cfg: TrainConfig, device: torch.device) -> List[Evaluator]:
    evaluators = []
    tokenizer = Tokenizer.from_train_config(cfg)
    for eval_cfg in cfg.evaluators:
        evaluators.append(build_evaluator(cfg, eval_cfg, tokenizer, device))
    return evaluators
