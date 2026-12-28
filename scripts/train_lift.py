"""
Training script for LIFT models.

Run this script with torchrun:
    torchrun --nproc_per_node=N scripts/train_lift.py <config.yaml> [--state_config.<field>=<value> ...]

This extends standard OLMo training: at every position the student also receives a state, the
teacher's top-k next-token distribution from the previous position, embedded and fused into the
token embedding. The loss is next-token cross-entropy, optionally plus a top-k KD term against the
same teacher distribution. `--state_config.*` flags set the fields of `StateVectorConfig`.
"""

import dataclasses
import difflib
import gzip
import logging
import os
import sys
from datetime import timedelta
from pathlib import Path
from typing import Optional, TextIO

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import wandb
from packaging import version
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from olmo.config import (
    CheckpointType,
    DDPGradSyncMode,
    DistributedStrategy,
    TrainConfig,
)
from olmo.data.collator import DataCollator
from olmo.data.state_vector_collator import StateVectorDataCollator
from olmo.eval import build_evaluators
from olmo.exceptions import OLMoCliError, OLMoConfigurationError
from olmo.state_vector_model import StateVectorOLMo, StateVectorConfig
from olmo.state_vector_trainer import StateVectorTrainer
from olmo.optim import BoltOnWarmupScheduler, build_optimizer, build_scheduler
from olmo.torch_util import (
    SingleAccelerator,
    barrier,
    get_default_device,
    get_global_rank,
    get_local_rank,
    get_local_world_size,
    get_world_size,
    peak_gpu_memory,
    seed_all,
)
from olmo.util import (
    add_cached_path_clients,
    clean_opt,
    find_latest_checkpoint,
    log_extra_field,
    prepare_cli_environment,
)

log = logging.getLogger("train_state_vector")

# Type alias for state configs
StateConfigType = StateVectorConfig


def _get_state_config_dict(state_config: StateConfigType) -> dict:
    """Convert state config to dict for W&B logging."""
    # Every field, derived from the dataclass rather than listed by hand, so a new field is logged
    # the moment it is declared.
    return {"model_type": "state_vector", **dataclasses.asdict(state_config)}


def build_state_config(state_config_overrides: dict) -> StateConfigType:
    """Build the state config from parsed ``--state_config.*`` CLI overrides.

    This is the single place that maps override keys onto config fields. Every recognized field
    must be wired in here, and BOTH ways of failing to honour an override RAISE:

    * a key that is not a field of the config at all (a typo) -> ValueError, with a difflib
      suggestion.
    * a key that IS a field but was never threaded into the constructor -> ValueError from the
      read-back check at the end.

    An override that is silently dropped does not break the run; it trains the default instead,
    so the run answers a different question than the one it was launched for.
    """
    model_type = state_config_overrides.get("model_type", "state_vector")
    if model_type != "state_vector":
        raise ValueError(f"unsupported --state_config.model_type={model_type!r}; only 'state_vector' is available")

    state_config = StateVectorConfig(
        teacher_model_name=state_config_overrides.get(
            "teacher_model_name", "allenai/OLMo-2-0425-1B-early-training"
        ),
        teacher_revision=state_config_overrides.get("teacher_revision", "stage1-step36000-tokens76B"),
        compile_teacher=state_config_overrides.get("compile_teacher", False),
        swiglu_fusion=state_config_overrides.get("swiglu_fusion", False),
        distill_logits=state_config_overrides.get("distill_logits", False),
        kd_temperature=state_config_overrides.get("kd_temperature", 2.0),
        kd_alpha=state_config_overrides.get("kd_alpha", 0.5),
        state_source=state_config_overrides.get("state_source", "teacher_probs"),
        vsv_embedding_mode=state_config_overrides.get("vsv_embedding_mode", "wte"),
        vsv_temperature=state_config_overrides.get("vsv_temperature", 1.0),
        vsv_top_k=state_config_overrides.get("vsv_top_k", 256),
        vsv_kd_lambda=state_config_overrides.get("vsv_kd_lambda", 0.0),
        vsv_kd_form=state_config_overrides.get("vsv_kd_form", "aggtail"),
        vsv_kd_top_k=state_config_overrides.get("vsv_kd_top_k", -1),
        # The KD term with no state input channel (a plain transformer trained with top-k KD).
        vsv_input_disable=state_config_overrides.get("vsv_input_disable", False),
        # Throughput options for the teacher top-k path; the defaults are the slower reference path.
        vsv_topk_select_bf16=state_config_overrides.get("vsv_topk_select_bf16", False),
        vsv_coverage_mode=state_config_overrides.get("vsv_coverage_mode", "all"),
        teacher_clone_logits=state_config_overrides.get("teacher_clone_logits", True),
        teacher_topk_microbatch_size=state_config_overrides.get("teacher_topk_microbatch_size", 2),
        vsv_quant_levels=state_config_overrides.get("vsv_quant_levels", 0),
        vsv_quant_codebook=state_config_overrides.get("vsv_quant_codebook", ""),
        vsv_embed_scatter_matmul=state_config_overrides.get("vsv_embed_scatter_matmul", False),
        # Prefix state dropout (dummy states); the defaults disable it.
        vsv_dummy_enable=state_config_overrides.get("vsv_dummy_enable", False),
        vsv_dummy_prob=state_config_overrides.get("vsv_dummy_prob", 0.0),
        vsv_dummy_kmax_frac=state_config_overrides.get("vsv_dummy_kmax_frac", 1.0),
        vsv_dummy_strategy=state_config_overrides.get("vsv_dummy_strategy", "prefix"),
        vsv_dummy_mode=state_config_overrides.get("vsv_dummy_mode", "vector"),
        vsv_dummy_pass_probs=state_config_overrides.get("vsv_dummy_pass_probs", "1.0"),
        vsv_dummy_loss_all_passes=state_config_overrides.get("vsv_dummy_loss_all_passes", False),
        vsv_selffeed_schedule=state_config_overrides.get("vsv_selffeed_schedule", "prefix"),
        vsv_self_teacher=state_config_overrides.get("vsv_self_teacher", False),
    )

    # Failure class 1 of 2: a key that is not a field of the config at all, i.e. a typo. This
    # raises rather than warns: `--state_config.kd_temperatur=1.0` would otherwise train at the
    # kd_temperature default of 2.0 under a command line that asks for 1.0.
    valid_keys = {f.name for f in dataclasses.fields(state_config)} | {"model_type"}
    unknown = sorted(set(state_config_overrides) - valid_keys)
    if unknown:
        hints = []
        for key in unknown:
            close = difflib.get_close_matches(key, sorted(valid_keys), n=3, cutoff=0.6)
            hints.append(f"{key!r}" + (f" (did you mean {' / '.join(repr(c) for c in close)}?)" if close else ""))
        raise ValueError(
            f"unrecognized --state_config.* override key(s) for {type(state_config).__name__}: "
            + ", ".join(hints)
            + ". This is fatal rather than ignorable: an ignored flag means the run trains something "
            "other than what its command line describes. Fix the spelling, or add the field to the "
            "config if it is genuinely new."
        )

    # Failure class 2 of 2: a key that IS a field of the config but was never threaded into the
    # constructor above. It passes the `valid_keys` filter and the run would train the default.
    # Reading the value back off the constructed config is the only check that covers it, so it
    # is a hard failure as well.
    dropped = {
        k: (v, getattr(state_config, k))
        for k, v in state_config_overrides.items()
        if k in valid_keys and k != "model_type" and getattr(state_config, k) != v
    }
    if dropped:
        raise ValueError(
            "--state_config.* override(s) did not reach the config: "
            + ", ".join(f"{k}: asked {want!r}, got {got!r}" for k, (want, got) in sorted(dropped.items()))
            + f". Wire the field into build_state_config's {type(state_config).__name__}(...) call."
        )

    # `kd_temperature` defaults to 2.0, and the read-back check above cannot catch a missing one:
    # it compares only the keys that were passed, and an omitted key is not among them. So a run
    # that actually uses the top-k KD term (vsv_kd_lambda > 0) must state its temperature
    # explicitly. Runs without the KD term, including the `distill_logits` baselines, which use the
    # 2.0 default on purpose, are not affected.
    if (
        getattr(state_config, "vsv_kd_lambda", 0.0) > 0
        and "kd_temperature" not in state_config_overrides
    ):
        raise ValueError(
            f"--state_config.vsv_kd_form={getattr(state_config, 'vsv_kd_form')!r} requires an "
            "explicit --state_config.kd_temperature. The field DEFAULTS TO 2.0, so omitting it "
            "silently trains a KD run at T=2.0 under a name that says otherwise. State the "
            "temperature even when it is 1.0."
        )

    return state_config


def build_state_vector_train_dataloader(
    cfg: TrainConfig,
    state_config: StateConfigType,
) -> DataLoader:
    """
    Build training dataloader with state vector collator.

    This is similar to build_train_dataloader but uses StateVectorDataCollator
    to extract teacher states on the fly.
    """
    import time
    from pathlib import Path
    from olmo.data import IterableDataset, build_memmap_dataset

    total_start = time.time()
    num_paths = len(cfg.data.paths) if cfg.data.paths else 0
    log.info(f"Building dataloader with {num_paths} data paths...")

    distill_logits = getattr(state_config, "distill_logits", False)
    if distill_logits:
        # Regular logits-KD: student is a plain LM; teacher logits are recomputed in the
        # train step, so the dataloader needs no teacher states.
        log.info("Distill-logits mode: using simple DataCollator (teacher logits computed in train step)")
        collator = DataCollator(
            pad_direction=cfg.data.pad_direction,
            pad_token_id=cfg.model.pad_token_id,
        )
    else:
        log.info("Parallel mode: using StateVectorDataCollator")
        log.info("VSV mode: StateVectorDataCollator will emit teacher top-k logits (no hidden states)")
        collator = StateVectorDataCollator(
            pad_direction=cfg.data.pad_direction,
            pad_token_id=cfg.model.pad_token_id,
            teacher_model_name=state_config.teacher_model_name,
            teacher_revision=state_config.teacher_revision,
            teacher_device=f"cuda:{get_local_rank()}" if torch.cuda.is_available() else "cpu",
            compile_teacher=state_config.compile_teacher,
            vsv_top_k=getattr(state_config, "vsv_top_k", 256),
            vsv_topk_select_bf16=getattr(state_config, "vsv_topk_select_bf16", False),
            vsv_coverage_mode=getattr(state_config, "vsv_coverage_mode", "all"),
            teacher_clone_logits=getattr(state_config, "teacher_clone_logits", True),
            teacher_topk_microbatch_size=getattr(state_config, "teacher_topk_microbatch_size", 2),
            # Snap the teacher's top-k log-ratios to a codebook, as a precomputed cache would store
            # them; off by default.
            vsv_quant_levels=getattr(state_config, "vsv_quant_levels", 0),
            vsv_quant_codebook=getattr(state_config, "vsv_quant_codebook", ""),
            # The self-teacher ablation: the collator emits a zero placeholder and never loads the
            # teacher. Validated on the model side (StateVectorOLMo raises unless the teacher is
            # provably inert), so this is a pure pass-through.
            vsv_self_teacher=getattr(state_config, "vsv_self_teacher", False),
            # The teacher's full-vocab logsumexp is returned only when the aggregated-tail KD term
            # runs. The reduction is computed anyway for the coverage metric; this flag only
            # controls whether the (B, T) tensor is returned.
            vsv_return_logsumexp=getattr(state_config, "vsv_kd_lambda", 0.0) > 0,
            vsv_kd_top_k=getattr(state_config, "vsv_kd_top_k", -1),
            vsv_kd_lse_temperature=getattr(state_config, "kd_temperature", 1.0),
        )

    # Build the underlying memmap dataset (THIS IS THE SLOW PART - fetches file sizes)
    seed = cfg.data.seed if cfg.data.seed is not None else cfg.seed
    base_dataset = build_memmap_dataset(cfg, cfg.data, include_instance_metadata=False)
    dataset_len = len(base_dataset)  # Triggers offset computation

    # Set up work directory and wrap with IterableDataset
    work_dir = Path(cfg.save_folder) / "train_data"
    if get_global_rank() == 0:
        work_dir.mkdir(exist_ok=True, parents=True)
    barrier()

    dataset = IterableDataset(
        base_dataset,
        cfg.global_train_batch_size,
        seed=seed,
        epoch=cfg.epoch or 0,
        shuffle=True,
        drop_last=cfg.data.drop_last,
        work_dir=work_dir,
    )

    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.device_train_batch_size,
        drop_last=cfg.data.drop_last,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        prefetch_factor=cfg.data.prefetch_factor if cfg.data.num_workers > 0 else None,
        persistent_workers=cfg.data.persistent_workers if cfg.data.num_workers > 0 else False,
        collate_fn=collator,
        timeout=cfg.data.timeout,
    )

    total_elapsed = time.time() - total_start
    log.info(f"Dataloader ready: {dataset_len:,} instances, built in {total_elapsed:.1f}s")

    return dataloader


def main(cfg: TrainConfig, state_config: StateConfigType) -> None:
    # Ensure run name set.
    if cfg.run_name is None:
        raise OLMoConfigurationError("--run_name is required")
    log_extra_field("run_name", cfg.run_name)

    # Sanity check
    if (cfg.reset_optimizer_state or cfg.reset_trainer_state) and cfg.load_path is None:
        log.warning(
            "You want to reset the optimizer or trainer state, but we're not loading from the checkpoint. The"
            "setting has no effect."
        )

    barrier()

    # Set CUDA device.
    if torch.cuda.is_available():
        torch.cuda.set_device(f"cuda:{get_local_rank()}")
        torch.cuda.empty_cache()
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Fill some configuration options.
    cfg.model.precision = cfg.precision
    cfg.device_train_batch_size = cfg.global_train_batch_size // get_world_size()
    assert cfg.device_train_batch_size is not None
    cfg.device_train_grad_accum = cfg.device_train_batch_size // cfg.device_train_microbatch_size
    if cfg.optimizer.no_decay_norm_and_bias is not None:
        log.warning(
            "You set the deprecated config option `no_decay_norm_and_bias`. For compatibility, this"
            "setting will take precedence over all other weight decay configurations. Please change"
            "your config to use `decay_norm_and_bias` and `decay_embeddings` instead."
        )
        cfg.optimizer.decay_norm_and_bias = not cfg.optimizer.no_decay_norm_and_bias
        cfg.optimizer.decay_embeddings = not cfg.optimizer.no_decay_norm_and_bias
        cfg.optimizer.no_decay_norm_and_bias = None

    # Display and save configuration (concise summary only).
    if get_global_rank() == 0:
        log.info(
            f"Config: model={cfg.model.n_layers}L/{cfg.model.d_model}d, "
            f"batch={cfg.global_train_batch_size}, lr={cfg.optimizer.learning_rate}, "
            f"max_duration={cfg.max_duration}, data_paths={len(cfg.data.paths) if cfg.data.paths else 0}"
        )
        log.info(
            f"State Vector: teacher={state_config.teacher_model_name.split('/')[-1]}@{state_config.teacher_revision}"
        )
        if not cfg.dry_run and (cfg.load_path is None or Path(cfg.load_path).parent != Path(cfg.save_folder)):
            save_path = Path(cfg.save_folder) / "config.yaml"
            if save_path.is_file() and not cfg.save_overwrite:
                raise OLMoConfigurationError(f"{save_path} already exists, use --save_overwrite to overwrite")
            else:
                log.info(f"Saving config to {save_path}")
                save_path.parent.mkdir(exist_ok=True, parents=True)
                cfg.save(save_path)
            del save_path

    barrier()

    # Maybe start W&B run.
    if cfg.wandb is not None and (get_global_rank() == 0 or not cfg.wandb.rank_zero_only):
        wandb_dir = Path(cfg.save_folder) / "wandb"
        wandb_dir.mkdir(parents=True, exist_ok=True)

        # Support resuming W&B runs via environment variables
        wandb_resume = os.environ.get("WANDB_RESUME", None)
        wandb_run_id = os.environ.get("WANDB_RUN_ID", None)

        wandb_kwargs = {
            "dir": str(wandb_dir),
            "project": cfg.wandb.project,
            "entity": cfg.wandb.entity,
            "group": cfg.wandb.group,
            "name": cfg.wandb.name,
            "tags": cfg.wandb.tags,
            "config": {
                **cfg.asdict(exclude=["wandb"]),
                "state_vector": _get_state_config_dict(state_config),
            },
        }

        # Add resume parameters if set
        if wandb_resume:
            wandb_kwargs["resume"] = wandb_resume
            log.info(f"W&B resume mode: {wandb_resume}")
        if wandb_run_id:
            wandb_kwargs["id"] = wandb_run_id
            log.info(f"W&B run ID: {wandb_run_id}")

        # Allow changing step values when resuming (enables eval_on_load at old steps)
        wandb_kwargs["settings"] = wandb.Settings(allow_val_change=True)
        wandb.init(**wandb_kwargs)

        # Define step metric for eval logging (allows logging at arbitrary steps)
        wandb.define_metric("trainer/global_step")

        # Configure eval metrics to use trainer/global_step as x-axis.
        # This allows eval_on_load to log at the checkpoint's step even when resuming.
        # Train metrics use wandb's default step (auto-increment) to avoid conflicts on resume.
        wandb.define_metric("eval/*", step_metric="trainer/global_step", summary="last")

    barrier()

    # Set seed.
    seed_all(cfg.seed)

    # Construct data loader with state vector collator.
    log.info("Building state vector training dataloader...")
    train_loader = build_state_vector_train_dataloader(cfg, state_config)
    log.info("Dataloader built")

    # Construct evaluators.
    evaluators = build_evaluators(cfg, device)
    barrier()

    # Initialize the model
    log.info("Building StateVectorOLMo model...")
    olmo_model = StateVectorOLMo(cfg.model, state_config)
    log.info(f"Total number of parameters: {olmo_model.num_params():,d}")
    log.info(f"Number of non-embedding parameters: {olmo_model.num_params(include_embedding=False):,d}")
    log.info(f"Peak GPU Memory (MB) before {cfg.distributed_strategy}: {int(peak_gpu_memory() or 0)}")

    # Compile one block at a time.
    if cfg.compile is not None:
        if cfg.model.block_group_size != 1:
            raise OLMoConfigurationError("Compile is only supported with block_group_size 1.")
        for block in olmo_model.transformer.blocks:
            block.compile(**cfg.compile.asdict())

    olmo_model.set_activation_checkpointing(cfg.activation_checkpointing)

    if cfg.distributed_strategy == DistributedStrategy.ddp:
        log.info("Wrapping model with DDP...")
        assert cfg.ddp is not None, "DistributedStrategy ddp needs cfg.ddp to be set!"

        if cfg.model.init_device != "cuda":
            raise OLMoConfigurationError("DDP does not work with init_device set to anything other than `cuda`.")

        if cfg.ddp.find_unused_params is True and cfg.ddp.grad_sync_mode != DDPGradSyncMode.micro_batch:
            raise OLMoConfigurationError(
                "`find_unused_params` is set to True. DDP needs to synchronize gradients for every micro-batch to avoid errors. Set `grad_sync_mode` to `micro_batch`."
            )

        param_init_fn = None
        dist_model = DDP(olmo_model.to(device), find_unused_parameters=cfg.ddp.find_unused_params)

    elif cfg.distributed_strategy == DistributedStrategy.fsdp:
        log.info("Wrapping model with FSDP...")
        assert cfg.fsdp is not None, "DistributedStrategy fsdp needs cfg.fsdp to be set!"
        wrap_policy = olmo_model.get_fsdp_wrap_policy(cfg.fsdp.wrapping_strategy)

        if version.parse(torch.__version__) >= version.parse("2.1.0"):

            def dummy_init_fn(module: torch.nn.Module) -> None:
                module.to_empty(device=get_default_device())

            param_init_fn = dummy_init_fn
        else:
            param_init_fn = None

        # Set up device mesh for hybrid sharding
        device_mesh = None
        hybrid_sharding_fsdp_kwargs = {}
        if cfg.fsdp.sharding_strategy in (ShardingStrategy.HYBRID_SHARD, ShardingStrategy._HYBRID_SHARD_ZERO2):
            if version.parse(torch.__version__) < version.parse("2.2.0"):
                raise OLMoConfigurationError(
                    "OLMo training does not correctly support hybrid sharding before torch 2.2.0"
                )

            from torch.distributed.device_mesh import init_device_mesh

            num_model_replicas = cfg.fsdp.hybrid_sharding_num_model_replicas or (
                get_world_size() // get_local_world_size()
            )

            if num_model_replicas <= 0:
                raise OLMoConfigurationError("fsdp.hybrid_sharding_num_model_replicas must be a positive integer")

            if get_world_size() % num_model_replicas != 0:
                raise OLMoConfigurationError("fsdp.hybrid_sharding_num_model_replicas must divide world size")

            device_mesh = init_device_mesh("cuda", (num_model_replicas, get_world_size() // num_model_replicas))
            hybrid_sharding_fsdp_kwargs["device_mesh"] = device_mesh

        dist_model = FSDP(
            olmo_model,
            sharding_strategy=cfg.fsdp.sharding_strategy,
            mixed_precision=cfg.fsdp_precision,
            auto_wrap_policy=wrap_policy,
            use_orig_params=cfg.fsdp.use_orig_params,
            limit_all_gathers=True,
            device_id=get_local_rank(),
            param_init_fn=param_init_fn,
            **hybrid_sharding_fsdp_kwargs,
        )
    elif cfg.distributed_strategy == DistributedStrategy.single:
        param_init_fn = None
        if olmo_model is None:
            raise OLMoConfigurationError("Model initialization failed.")
        olmo_model = olmo_model.to(device)
        dist_model = SingleAccelerator(olmo_model)

    # Initialize parameters if needed
    if param_init_fn is not None or cfg.distributed_strategy == DistributedStrategy.ddp:
        olmo_model.reset_parameters()

    log.info(f"Peak GPU Memory (MB) after {cfg.distributed_strategy}: {int(peak_gpu_memory() or 0)}")
    log.info("Model:")
    log.info(dist_model)

    # Construct optimizer and learning rate scheduler.
    optim = build_optimizer(cfg, dist_model)
    scheduler = build_scheduler(cfg)

    # Data indices file.
    indices_file: Optional[TextIO] = None
    if cfg.save_data_indices:
        indices_file_path = Path(cfg.save_folder) / f"data-indices/rank{get_global_rank()}.tsv.gz"
        if indices_file_path.exists() and not cfg.save_overwrite:
            raise OLMoConfigurationError(f"{indices_file_path} already exists, use --save_overwrite to overwrite")
        indices_file_path.parent.mkdir(exist_ok=True, parents=True)
        indices_file = gzip.open(indices_file_path, "wt")

    # Consolidate components into StateVectorTrainer object.
    with StateVectorTrainer(
        cfg=cfg,
        epoch=cfg.epoch,
        model=olmo_model,
        dist_model=dist_model,
        optim=optim,
        scheduler=scheduler,
        train_loader=train_loader,
        device=device,
        evaluators=evaluators,
        indices_file=indices_file,
        state_config=state_config,
    ) as trainer:
        if cfg.try_load_latest_save:
            checkpoint_dir = None
            if (
                cfg.save_folder is not None
                and (checkpoint_dir := find_latest_checkpoint(cfg.save_folder)) is not None
            ):
                log.info("Setting load path to local checkpoint %s", checkpoint_dir)
                cfg.load_path = str(checkpoint_dir)
            elif (
                cfg.remote_save_folder is not None
                and (checkpoint_dir := find_latest_checkpoint(cfg.remote_save_folder)) is not None
            ):
                log.info("Setting load path to remote checkpoint %s", checkpoint_dir)
                cfg.load_path = str(checkpoint_dir)
            if checkpoint_dir is not None and not cfg.restore_dataloader:
                log.info(
                    "You set restore_dataloader=False, but try_load_latest_save=True. If we were to run like "
                    "this, it would overwrite your previous checkpoints. I will assume you didn't mean that, "
                    "and set restore_dataloader=True."
                )
                cfg.restore_dataloader = True
            if checkpoint_dir is not None and cfg.reset_trainer_state:
                log.info(
                    "You set both reset_trainer_state=True, and try_load_latest_save=True. If we were to "
                    "run like this, it would reset your trainer state right now even though we're in the "
                    "middle of a run. I will assume you didn't mean that, and set "
                    "reset_trainer_state=False."
                )
                cfg.reset_trainer_state = False
            if checkpoint_dir is not None and cfg.reset_optimizer_state:
                log.info(
                    "You set both reset_optimizer_state=True, and try_load_latest_save=True. If we were to "
                    "run like this, it would reset your optimizer state right now even though we're in the "
                    "middle of a run. I will assume you didn't mean that, and set "
                    "reset_optimizer_state=False."
                )
                cfg.reset_optimizer_state = False

        if not cfg.dry_run and not cfg.no_pre_train_checkpoint and cfg.load_path is None:
            if cfg.distributed_strategy == DistributedStrategy.ddp:
                checkpoint_type = CheckpointType.unsharded
                if cfg.save_interval_unsharded is None:
                    log.warning(
                        "DDP requires setting `save_interval_unsharded`. Using the value set for `save_interval`."
                    )
                    cfg.save_interval_unsharded = cfg.save_interval
                if cfg.save_num_unsharded_checkpoints_to_keep == 0:
                    log.warning(
                        "DDP requires setting `save_num_unsharded_checkpoints_to_keep`. Using the value set for `save_num_checkpoints_to_keep`."
                    )
                    cfg.save_num_unsharded_checkpoints_to_keep = cfg.save_num_checkpoints_to_keep
            elif cfg.distributed_strategy == DistributedStrategy.fsdp:
                checkpoint_type = (
                    CheckpointType.sharded if cfg.save_num_checkpoints_to_keep != 0 else CheckpointType.unsharded
                )
            elif cfg.distributed_strategy == DistributedStrategy.single:
                checkpoint_type = CheckpointType.unsharded
                if cfg.save_interval_unsharded is None:
                    log.warning(
                        "single accelerator training requires setting `save_interval_unsharded`. Using the value set for `save_interval`."
                    )
                    cfg.save_interval_unsharded = cfg.save_interval
                if cfg.save_num_unsharded_checkpoints_to_keep == 0:
                    log.warning(
                        "single accelerator training requires setting `save_num_unsharded_checkpoints_to_keep`. Using the value set for `save_num_checkpoints_to_keep`."
                    )
                    cfg.save_num_unsharded_checkpoints_to_keep = cfg.save_num_checkpoints_to_keep

            # Skip pre-train checkpoint for FSDP (checkpointing has compatibility issues)
            # For single GPU mode, still try to save a checkpoint up-front
            if cfg.distributed_strategy != DistributedStrategy.fsdp:
                log.info("Saving pre-train checkpoint...")
                checkpoint_path, local_checkpoint_cache = trainer.save_checkpoint(checkpoint_type=checkpoint_type)
                log.info(f"Checkpoint saved to {checkpoint_path}")

                # Verify that we can load it
                log.info("Attempting to load pre-train checkpoint...")
                trainer.restore_checkpoint(
                    checkpoint_path, checkpoint_type=checkpoint_type, local_cache=local_checkpoint_cache
                )
                log.info("Checkpoint successfully loaded")
            else:
                log.info("Skipping pre-train checkpoint (FSDP mode)")

        if cfg.load_path is not None:
            log.info(f"Loading checkpoint from {cfg.load_path}...")
            trainer.restore_checkpoint(
                cfg.load_path,
                load_optimizer_state=not cfg.reset_optimizer_state,
                load_trainer_state=not cfg.reset_trainer_state,
                sharded_checkpointer=cfg.load_path_sharded_checkpointer,
            )
            log.info("Checkpoint successfully loaded")

            if cfg.reset_optimizer_state and not cfg.reset_trainer_state:
                trainer.scheduler = BoltOnWarmupScheduler.wrap(
                    trainer.scheduler,
                    trainer.global_step,
                    int(trainer.global_step + cfg.scheduler.t_warmup),
                )

        if cfg.force_save_unsharded and cfg.distributed_strategy != DistributedStrategy.ddp:
            log.info("Saving unsharded checkpoint...")
            checkpoint_path, _ = trainer.save_checkpoint(checkpoint_type=CheckpointType.unsharded)
            log.info(f"Unsharded checkpoint saved to {checkpoint_path}")

        if not cfg.dry_run:
            log.info("Starting state vector training...")
            trainer.fit()
            log.info("Training complete")
        else:
            log.info("Dry run complete")


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError as e:
        print(f"failed to set multiprocessing start method: {e}")
    log.info(f"Multiprocessing start method set to '{mp.get_start_method()}'")

    if torch.cuda.is_available():
        # Set CUDA device.
        torch.cuda.set_device(f"cuda:{get_local_rank()}")

        # Initialize process group.
        device_as_string = f"cuda:{get_local_rank()}"
        torch.cuda.set_device(device_as_string)
        # OLMO_DIST_TIMEOUT_MIN: the collective timeout in minutes, 30 by default. On a slow shared
        # filesystem, config and data-path validation can hold a rank at the first barrier for
        # longer than that, so a launcher may raise it.
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(minutes=int(os.environ.get("OLMO_DIST_TIMEOUT_MIN", "30"))),
            device_id=torch.device(device_as_string),
        )
    elif torch.backends.mps.is_available():
        if not os.getenv("RANK"):
            os.environ["RANK"] = "0"
        if not os.getenv("WORLD_SIZE"):
            os.environ["WORLD_SIZE"] = "1"
        if not os.getenv("MASTER_ADDR"):
            os.environ["MASTER_ADDR"] = "0.0.0.0"
        if not os.getenv("MASTER_PORT"):
            os.environ["MASTER_PORT"] = "24501"
        dist.init_process_group(backend="gloo", timeout=timedelta(minutes=30))
    else:
        dist.init_process_group(backend="gloo", timeout=timedelta(minutes=30))

    log.info("Process group initialized")

    prepare_cli_environment()
    log.info("CLI environment prepared")

    add_cached_path_clients()

    try:
        yaml_path, args_list = sys.argv[1], sys.argv[2:]
    except IndexError:
        raise OLMoCliError(f"Usage: {sys.argv[0]} [CONFIG_PATH] [OPTIONS]")

    # Filter out --state_config.* args before passing to TrainConfig (they're handled separately)
    train_config_args = [arg for arg in args_list if not arg.startswith("--state_config.")]
    cfg = TrainConfig.load(yaml_path, [clean_opt(s) for s in train_config_args])

    if torch.backends.mps.is_available():
        log.info("Device is MPS. Updating config...")
        cfg.model.init_device = "mps"
        cfg.distributed_strategy = "single"  # type: ignore

    if not torch.cuda.is_available() and not torch.backends.mps.is_available():
        log.info("Device is CPU. Updating config...")
        cfg.model.init_device = "cpu"
        cfg.distributed_strategy = "single"  # type: ignore

    # Parse state_config overrides from CLI (--state_config.key=value)
    state_config_overrides = {}
    for arg in args_list:
        if arg.startswith("--state_config."):
            key_value = arg[len("--state_config.") :]
            if "=" in key_value:
                key, value = key_value.split("=", 1)
            else:
                # Handle --state_config.key value format (next arg would be value)
                key = key_value
                value = "true"  # Default for flags
            # Convert value types
            if value.lower() in ("true", "false"):
                value = value.lower() == "true"
            elif value.replace(".", "", 1).replace("-", "", 1).isdigit():
                value = float(value) if "." in value else int(value)
            state_config_overrides[key] = value

    # Build the state config from the parsed overrides (single wiring point).
    state_config = build_state_config(state_config_overrides)

    log.info(f"State fusion: swiglu_fusion={state_config.swiglu_fusion}")

    main(cfg, state_config)
