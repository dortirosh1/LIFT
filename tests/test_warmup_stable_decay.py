"""
Tests for the WSD (warmup -> stable -> decay) scheduler.
"""

import pytest

from olmo.config import (
    SchedulerConfig,
    SchedulerDecayShape,
    SchedulerType,
    SchedulerUnits,
    TrainConfig,
)
from olmo.optim import LinearWithWarmup, WarmupStableDecay, build_scheduler

# A representative recipe these tests are written against.
PEAK_LR = 6e-4
WARMUP = 2_097_152_000  # tokens
BRANCH = 20_000_000_000  # a trunk checkpoint we want to cool down
DECAY_END = 23_000_000_000  # 3B-token cooldown


def wsd(
    warmup=WARMUP,
    t_decay_start=None,
    t_max=None,
    alpha_f=0.0,
    warmup_min_lr=0.0,
    decay_shape=SchedulerDecayShape.linear,
):
    return WarmupStableDecay(
        grad_clip_warmup_steps=None,
        grad_clip_warmup_factor=None,
        warmup_min_lr=warmup_min_lr,
        warmup_steps=warmup,
        t_decay_start=t_decay_start,
        alpha_f=alpha_f,
        t_max=t_max,
        decay_shape=decay_shape,
    )


def test_warmup_is_linear_from_warmup_min_lr_to_peak():
    s = wsd()
    assert s.get_lr(PEAK_LR, 0, DECAY_END) == pytest.approx(0.0)
    assert s.get_lr(PEAK_LR, WARMUP // 2, DECAY_END) == pytest.approx(PEAK_LR / 2)
    assert s.get_lr(PEAK_LR, WARMUP, DECAY_END) == pytest.approx(PEAK_LR)


def test_trunk_without_branch_point_never_decays():
    """The whole point of the trunk: no budget baked in, so it can be extended forever."""
    s = wsd(t_decay_start=None, t_max=None)
    for step in [WARMUP, 10_000_000_000, 100_000_000_000, 10**15]:
        assert s.get_lr(PEAK_LR, step, DECAY_END) == pytest.approx(PEAK_LR)


def test_trunk_ignores_max_steps_so_max_duration_does_not_leak_into_the_lr():
    """max_duration controls when we stop, not the LR — that is what makes runs extensible."""
    s = wsd()
    a = s.get_lr(PEAK_LR, 15_000_000_000, 24_000_000_000)
    b = s.get_lr(PEAK_LR, 15_000_000_000, 100_000_000_000)
    assert a == b == pytest.approx(PEAK_LR)


def test_cooldown_seam_is_continuous_at_the_branch_point():
    """
    The bug this scheduler exists to avoid: LinearWithWarmup anchors its decay at the origin, so
    branching at an absolute step N gives lr*(1 - N/t_max) at the seam instead of lr.
    """
    s = wsd(t_decay_start=BRANCH, t_max=DECAY_END)
    assert s.get_lr(PEAK_LR, BRANCH, DECAY_END) == pytest.approx(PEAK_LR)
    assert s.get_lr(PEAK_LR, BRANCH - 1, DECAY_END) == pytest.approx(PEAK_LR)

    naive = LinearWithWarmup(
        grad_clip_warmup_steps=None,
        grad_clip_warmup_factor=None,
        warmup_min_lr=0.0,
        warmup_steps=0,
        alpha_f=0.0,
        t_max=DECAY_END,
    )
    # ~13% of peak instead of 100% — an 87% LR crash at the seam.
    assert naive.get_lr(PEAK_LR, BRANCH, DECAY_END) == pytest.approx(PEAK_LR * (1 - BRANCH / DECAY_END))
    assert naive.get_lr(PEAK_LR, BRANCH, DECAY_END) < 0.2 * PEAK_LR


def test_cooldown_is_linear_to_alpha_f_and_clamps_past_t_max():
    s = wsd(t_decay_start=BRANCH, t_max=DECAY_END)
    mid = BRANCH + (DECAY_END - BRANCH) // 2
    assert s.get_lr(PEAK_LR, mid, DECAY_END) == pytest.approx(PEAK_LR / 2, rel=1e-6)
    assert s.get_lr(PEAK_LR, DECAY_END, DECAY_END) == pytest.approx(0.0)
    assert s.get_lr(PEAK_LR, DECAY_END + 10**9, DECAY_END) == pytest.approx(0.0)


def test_cooldown_respects_nonzero_alpha_f():
    s = wsd(t_decay_start=BRANCH, t_max=DECAY_END, alpha_f=0.1)
    assert s.get_lr(PEAK_LR, DECAY_END, DECAY_END) == pytest.approx(PEAK_LR * 0.1)
    mid = BRANCH + (DECAY_END - BRANCH) // 2
    assert s.get_lr(PEAK_LR, mid, DECAY_END) == pytest.approx((PEAK_LR + PEAK_LR * 0.1) / 2, rel=1e-6)


def test_lr_is_monotonically_non_increasing_after_warmup():
    s = wsd(t_decay_start=BRANCH, t_max=DECAY_END)
    prev = PEAK_LR + 1
    for step in range(WARMUP, DECAY_END + 10**9, 10**8):
        lr = s.get_lr(PEAK_LR, step, DECAY_END)
        assert lr <= prev + 1e-12
        prev = lr


def test_branch_point_before_warmup_end_is_clamped_not_inverted():
    """A misconfigured branch must not produce a decay that runs backwards through warmup."""
    s = wsd(t_decay_start=WARMUP // 2, t_max=DECAY_END)
    assert s.get_lr(PEAK_LR, WARMUP, DECAY_END) == pytest.approx(PEAK_LR)
    assert s.get_lr(PEAK_LR, WARMUP + 1000, DECAY_END) <= PEAK_LR


def test_degenerate_window_drops_to_alpha_f_instead_of_dividing_by_zero():
    s = wsd(t_decay_start=BRANCH, t_max=BRANCH)
    assert s.get_lr(PEAK_LR, BRANCH + 1, BRANCH) == pytest.approx(0.0)


def test_build_scheduler_wires_trunk_config():
    cfg = TrainConfig(
        scheduler=SchedulerConfig(
            name=SchedulerType.warmup_stable_decay,
            units=SchedulerUnits.tokens,
            t_warmup=WARMUP,
            alpha_f=0.0,
        )
    )
    s = build_scheduler(cfg)
    assert isinstance(s, WarmupStableDecay)
    assert s.t_decay_start is None
    assert s.get_lr(PEAK_LR, 50_000_000_000, 24_000_000_000) == pytest.approx(PEAK_LR)


def test_build_scheduler_wires_cooldown_branch_config():
    cfg = TrainConfig(
        scheduler=SchedulerConfig(
            name=SchedulerType.warmup_stable_decay,
            units=SchedulerUnits.tokens,
            t_warmup=WARMUP,
            t_decay_start=BRANCH,
            t_max=DECAY_END,
            alpha_f=0.0,
        )
    )
    s = build_scheduler(cfg)
    assert isinstance(s, WarmupStableDecay)
    assert s.get_lr(PEAK_LR, BRANCH, DECAY_END) == pytest.approx(PEAK_LR)
    assert s.get_lr(PEAK_LR, DECAY_END, DECAY_END) == pytest.approx(0.0)


def test_config_roundtrips_through_serialization():
    """t_decay_start must survive save/load, or a resumed branch silently loses its cooldown."""
    cfg = SchedulerConfig(
        name=SchedulerType.warmup_stable_decay,
        units=SchedulerUnits.tokens,
        t_warmup=WARMUP,
        t_decay_start=BRANCH,
        t_max=DECAY_END,
        alpha_f=0.0,
    )
    restored = SchedulerConfig.new(**cfg.asdict())
    assert restored.t_decay_start == BRANCH
    assert restored.name == SchedulerType.warmup_stable_decay
    assert restored.t_max == DECAY_END


TRUNK_YAML = f"""
run_name: wsd-trunk
save_folder: /tmp/wsd-trunk
optimizer:
  learning_rate: {PEAK_LR}
scheduler:
  name: warmup_stable_decay
  units: tokens
  t_warmup: {WARMUP}
  alpha_f: 0.0
"""


def test_trunk_yaml_parses_and_never_decays(tmp_path):
    path = tmp_path / "trunk.yaml"
    path.write_text(TRUNK_YAML)
    cfg = TrainConfig.load(path, validate_paths=False)
    s = build_scheduler(cfg)
    assert isinstance(s, WarmupStableDecay)
    assert s.get_lr(PEAK_LR, 100_000_000_000, 24_000_000_000) == pytest.approx(PEAK_LR)


def test_cooldown_branch_is_a_dotlist_override_of_the_trunk_yaml(tmp_path):
    """A branch is launched as the trunk config plus two CLI flags — this is that path."""
    path = tmp_path / "trunk.yaml"
    path.write_text(TRUNK_YAML)
    cfg = TrainConfig.load(
        path,
        overrides=[f"scheduler.t_decay_start={BRANCH}", f"scheduler.t_max={DECAY_END}"],
        validate_paths=False,
    )
    assert cfg.scheduler.t_decay_start == BRANCH
    s = build_scheduler(cfg)
    assert s.get_lr(PEAK_LR, BRANCH, DECAY_END) == pytest.approx(PEAK_LR)
    mid = BRANCH + (DECAY_END - BRANCH) // 2
    assert s.get_lr(PEAK_LR, mid, DECAY_END) == pytest.approx(PEAK_LR / 2, rel=1e-6)
    assert s.get_lr(PEAK_LR, DECAY_END, DECAY_END) == pytest.approx(0.0)


# ---------------------------------------------------------------------------------------------
# Cooldown shape: linear (the default) vs inverse-proportional.
#
# `inv_prop` is Eq. 8 of Wen et al. 2024, "Understanding Warmup-Stable-Decay Learning Rates: A
# River Valley Loss Landscape Perspective" (arXiv:2410.05192), which they use for every
# experiment: the RECIPROCAL of the LR is interpolated linearly,
#
#     1 / lr(t)  =  (t/T) * (1/eta_min)  +  (1 - t/T) * (1/eta_max),   t in {0..T}
#
# Their regime is a cooldown over 10% of the tokens seen with eta_min = 0.1 * eta_peak.
# ---------------------------------------------------------------------------------------------

ALPHA_F = 0.1  # Wen et al.'s eta_min = 0.1 * eta_peak; inv_prop cannot use 0.0


def eq8(frac, eta_max=PEAK_LR, eta_min=PEAK_LR * ALPHA_F):
    """Wen et al. Eq. 8, written out here so the test never asks the implementation for its own answer."""
    return 1.0 / (frac * (1.0 / eta_min) + (1.0 - frac) * (1.0 / eta_max))


def linear_lr(frac, eta_max=PEAK_LR, eta_min=PEAK_LR * ALPHA_F):
    """The linear cooldown formula, likewise written out independently."""
    return eta_min + (eta_max - eta_min) * (1.0 - frac)


def inv_prop(**kwargs):
    kwargs.setdefault("alpha_f", ALPHA_F)
    return wsd(decay_shape=SchedulerDecayShape.inv_prop, **kwargs)


def test_decay_shape_defaults_to_linear_everywhere():
    """A config that never mentions decay_shape gets the linear cooldown."""
    assert SchedulerConfig().decay_shape == SchedulerDecayShape.linear
    s = WarmupStableDecay(  # note: decay_shape deliberately not passed
        grad_clip_warmup_steps=None,
        grad_clip_warmup_factor=None,
        warmup_min_lr=0.0,
        warmup_steps=WARMUP,
        t_decay_start=BRANCH,
        t_max=DECAY_END,
        alpha_f=ALPHA_F,
    )
    assert s.decay_shape == SchedulerDecayShape.linear
    # …and through the config path a YAML without the field parses to the same thing.
    cfg = TrainConfig(
        scheduler=SchedulerConfig(
            name=SchedulerType.warmup_stable_decay, units=SchedulerUnits.tokens, t_warmup=WARMUP
        )
    )
    assert build_scheduler(cfg).decay_shape == SchedulerDecayShape.linear  # type: ignore[attr-defined]


def test_default_shape_reproduces_the_pre_change_linear_trace():
    """Regression guard: the default trace must not move, or resumed runs change schedule."""
    for alpha_f in (0.0, 0.1):
        s = wsd(t_decay_start=BRANCH, t_max=DECAY_END, alpha_f=alpha_f)
        eta_min = PEAK_LR * alpha_f
        for step in range(BRANCH, DECAY_END + 1, 10**8):
            frac = (step - BRANCH) / (DECAY_END - BRANCH)
            expected = linear_lr(frac, eta_max=PEAK_LR, eta_min=eta_min)
            assert s.get_lr(PEAK_LR, step, DECAY_END) == pytest.approx(expected, rel=1e-12)


def test_inv_prop_endpoints_are_exact():
    s = inv_prop(t_decay_start=BRANCH, t_max=DECAY_END)
    assert s.get_lr(PEAK_LR, BRANCH, DECAY_END) == PEAK_LR
    assert s.get_lr(PEAK_LR, BRANCH - 1, DECAY_END) == PEAK_LR
    assert s.get_lr(PEAK_LR, DECAY_END, DECAY_END) == PEAK_LR * ALPHA_F
    assert s.get_lr(PEAK_LR, DECAY_END + 10**9, DECAY_END) == PEAK_LR * ALPHA_F


def test_inv_prop_matches_equation_8_at_interior_fractions():
    s = inv_prop(t_decay_start=BRANCH, t_max=DECAY_END)
    window = DECAY_END - BRANCH
    for frac in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
        step = BRANCH + round(frac * window)
        assert s.get_lr(PEAK_LR, step, DECAY_END) == pytest.approx(eq8(frac), rel=1e-12)
    # Spot values, hand-computed for peak 6e-4 -> 6e-5: 1/(0.5/6e-5 + 0.5/6e-4) = 1.0909e-4.
    assert s.get_lr(PEAK_LR, BRANCH + window // 2, DECAY_END) == pytest.approx(1.0909091e-4, rel=1e-6)
    assert s.get_lr(PEAK_LR, BRANCH + window // 4, DECAY_END) == pytest.approx(1.8461538e-4, rel=1e-6)


def test_inv_prop_is_strictly_decreasing_across_the_cooldown():
    s = inv_prop(t_decay_start=BRANCH, t_max=DECAY_END)
    prev = s.get_lr(PEAK_LR, BRANCH, DECAY_END)
    for step in range(BRANCH + 10**7, DECAY_END + 1, 10**7):
        lr = s.get_lr(PEAK_LR, step, DECAY_END)
        assert lr < prev
        prev = lr
    assert prev == PEAK_LR * ALPHA_F


def test_inv_prop_decays_strictly_faster_than_linear_everywhere_inside():
    lin = wsd(t_decay_start=BRANCH, t_max=DECAY_END, alpha_f=ALPHA_F)
    inv = inv_prop(t_decay_start=BRANCH, t_max=DECAY_END)
    for step in range(BRANCH + 10**7, DECAY_END, 10**7):
        assert inv.get_lr(PEAK_LR, step, DECAY_END) < lin.get_lr(PEAK_LR, step, DECAY_END)
    # …and identical at the two endpoints, so this is a shape change, not a range change.
    for step in (BRANCH, DECAY_END):
        assert inv.get_lr(PEAK_LR, step, DECAY_END) == pytest.approx(lin.get_lr(PEAK_LR, step, DECAY_END))


def test_inv_prop_rejects_alpha_f_zero_but_linear_still_allows_it():
    with pytest.raises(ValueError, match="alpha_f"):
        wsd(t_decay_start=BRANCH, t_max=DECAY_END, alpha_f=0.0, decay_shape=SchedulerDecayShape.inv_prop)
    # The error names both fields so the fix is obvious from the message alone.
    with pytest.raises(ValueError, match="decay_shape"):
        wsd(alpha_f=0.0, decay_shape=SchedulerDecayShape.inv_prop)
    # alpha_f=0.0 is the *recommended* setting for the default shape and must keep working.
    s = wsd(t_decay_start=BRANCH, t_max=DECAY_END, alpha_f=0.0)
    assert s.get_lr(PEAK_LR, DECAY_END, DECAY_END) == pytest.approx(0.0)


def test_warmup_and_open_ended_trunk_are_identical_under_both_shapes():
    lin = wsd(alpha_f=ALPHA_F)
    inv = inv_prop()
    for step in [0, WARMUP // 4, WARMUP // 2, WARMUP, 10**10, 10**11, 10**15]:
        assert inv.get_lr(PEAK_LR, step, DECAY_END) == lin.get_lr(PEAK_LR, step, DECAY_END)
    assert inv.get_lr(PEAK_LR, WARMUP, DECAY_END) == pytest.approx(PEAK_LR)
    assert inv.get_lr(PEAK_LR, 10**15, DECAY_END) == pytest.approx(PEAK_LR)
    # The trunk still ignores max_duration under inv_prop.
    assert inv.get_lr(PEAK_LR, 15_000_000_000, 24_000_000_000) == inv.get_lr(
        PEAK_LR, 15_000_000_000, 100_000_000_000
    )


def test_inv_prop_degenerate_window_drops_to_alpha_f():
    s = inv_prop(t_decay_start=BRANCH, t_max=BRANCH)
    assert s.get_lr(PEAK_LR, BRANCH + 1, BRANCH) == pytest.approx(PEAK_LR * ALPHA_F)


def test_build_scheduler_wires_decay_shape():
    cfg = TrainConfig(
        scheduler=SchedulerConfig(
            name=SchedulerType.warmup_stable_decay,
            units=SchedulerUnits.tokens,
            t_warmup=WARMUP,
            t_decay_start=BRANCH,
            t_max=DECAY_END,
            alpha_f=ALPHA_F,
            decay_shape=SchedulerDecayShape.inv_prop,
        )
    )
    s = build_scheduler(cfg)
    assert isinstance(s, WarmupStableDecay)
    assert s.decay_shape == SchedulerDecayShape.inv_prop
    window = DECAY_END - BRANCH
    assert s.get_lr(PEAK_LR, BRANCH + window // 2, DECAY_END) == pytest.approx(eq8(0.5), rel=1e-9)


def test_decay_shape_roundtrips_through_serialization():
    """Like t_decay_start: if the shape is lost on resume the branch silently reverts to linear."""
    cfg = SchedulerConfig(
        name=SchedulerType.warmup_stable_decay,
        units=SchedulerUnits.tokens,
        t_warmup=WARMUP,
        t_decay_start=BRANCH,
        t_max=DECAY_END,
        alpha_f=ALPHA_F,
        decay_shape=SchedulerDecayShape.inv_prop,
    )
    restored = SchedulerConfig.new(**cfg.asdict())
    assert restored.decay_shape == SchedulerDecayShape.inv_prop
    assert SchedulerConfig.new(**SchedulerConfig().asdict()).decay_shape == SchedulerDecayShape.linear


def test_inv_prop_branch_is_a_dotlist_override_of_the_trunk_yaml(tmp_path):
    """The launch path: trunk YAML + three CLI flags."""
    path = tmp_path / "trunk.yaml"
    path.write_text(TRUNK_YAML)
    cfg = TrainConfig.load(
        path,
        overrides=[
            f"scheduler.t_decay_start={BRANCH}",
            f"scheduler.t_max={DECAY_END}",
            f"scheduler.alpha_f={ALPHA_F}",
            "scheduler.decay_shape=inv_prop",
        ],
        validate_paths=False,
    )
    assert cfg.scheduler.decay_shape == SchedulerDecayShape.inv_prop
    s = build_scheduler(cfg)
    window = DECAY_END - BRANCH
    assert s.get_lr(PEAK_LR, BRANCH, DECAY_END) == PEAK_LR
    assert s.get_lr(PEAK_LR, BRANCH + window // 10, DECAY_END) == pytest.approx(eq8(0.1), rel=1e-6)
    assert s.get_lr(PEAK_LR, DECAY_END, DECAY_END) == PEAK_LR * ALPHA_F


def test_inv_prop_yaml_with_alpha_f_zero_fails_at_build_time(tmp_path):
    """The trunk YAML's alpha_f: 0.0 plus inv_prop is the easy mistake; it must not run."""
    path = tmp_path / "trunk.yaml"
    path.write_text(TRUNK_YAML)
    cfg = TrainConfig.load(
        path,
        overrides=[
            f"scheduler.t_decay_start={BRANCH}",
            f"scheduler.t_max={DECAY_END}",
            "scheduler.decay_shape=inv_prop",
        ],
        validate_paths=False,
    )
    with pytest.raises(ValueError, match="alpha_f"):
        build_scheduler(cfg)
