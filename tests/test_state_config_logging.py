"""Guards on what `scripts/train_lift.py` logs to W&B as the state config.

A hand-written logging dict has to be edited every time a field is added to
`StateVectorConfig`, and drifts. A run whose logged config omits a field cannot confirm that
setting from its own W&B config snapshot.

`build_state_config` cannot drift the same way because it has a read-back check that raises
(train_lift.py, "override(s) did not reach the config"). This file gives the LOGGING
dict the same structural guarantee: a new field on the dataclass is a test failure until it
appears in the logged config.

IT ALSO GUARDS THE TWO `--state_config.*` FAILURE CLASSES, which are disjoint and both fatal:

  * a key that is NOT a field of the config -- a TYPO. If this only warned, the run would
    proceed on the default, so `--state_config.kd_temperatur=1.0` would train at the 2.0
    default. It raises, with a `difflib` suggestion. See `test_unknown_state_config_key_raises`.
  * a key that IS a field but never reached the constructor -- the read-back check.

Both must raise. The launch command is the run's record of intent, so a flag that does not take
means the run trains something other than what the command describes.
"""

import dataclasses

from olmo.state_vector_model import StateVectorConfig
from tests._paths import load_train_lift as _load_train_script


def test_every_state_config_field_is_logged():
    """THE ANTI-DRIFT GUARD. Every dataclass field must appear in the logged dict."""
    mod = _load_train_script()
    cfg = StateVectorConfig()
    logged = mod._get_state_config_dict(cfg)

    field_names = {f.name for f in dataclasses.fields(StateVectorConfig)}
    missing = sorted(field_names - set(logged))
    assert not missing, (
        f"{len(missing)} StateVectorConfig field(s) are missing from the W&B config dict: {missing}. "
        "Every field must be logged -- an arm that cannot read its own settings back off W&B "
        "cannot be audited. _get_state_config_dict should be dataclasses.asdict()-based."
    )
    assert logged["model_type"] == "state_vector", "the model_type dispatch key must survive"
    print(f"[OK] all {len(field_names)} StateVectorConfig fields are in the logged config dict")


def test_logged_values_match_the_config():
    """It must log the ACTUAL values, not the defaults."""
    mod = _load_train_script()
    cfg = StateVectorConfig(
        state_source="teacher_probs",
        vsv_top_k=2048,
        vsv_kd_lambda=0.3333,
        vsv_dummy_enable=True,
        vsv_dummy_prob=0.5,
        vsv_dummy_kmax_frac=1.0,
        vsv_dummy_pass_probs="1.0",
        swiglu_fusion=True,
    )
    logged = mod._get_state_config_dict(cfg)
    for name in (f.name for f in dataclasses.fields(StateVectorConfig)):
        assert logged[name] == getattr(cfg, name), (
            f"logged {name}={logged[name]!r} but config holds {getattr(cfg, name)!r}"
        )
    # The fields the drift actually hid, named explicitly so a regression is legible.
    assert logged["vsv_dummy_enable"] is True and logged["vsv_dummy_prob"] == 0.5
    assert logged["vsv_dummy_kmax_frac"] == 1.0 and logged["vsv_dummy_pass_probs"] == "1.0"
    print("[OK] logged values are the config's own, including the whole vsv_dummy_* block")


def test_a_kd_arm_must_state_its_temperature():
    """`kd_temperature` DEFAULTS TO 2.0, so a run that forgets it trains at T=2 silently.

    The read-back guard below cannot catch this: it only compares overrides that were actually
    PASSED against the built config, and an omitted flag is not in that dict. But
    build_state_config holds the overrides dict itself, so it can see the omission directly --
    which is the difference between a guard that can catch this class and one that cannot.
    """
    mod = _load_train_script()
    base = {"model_type": "state_vector", "state_source": "teacher_probs", "vsv_kd_lambda": 1.0 / 3.0}

    try:
        mod.build_state_config({**base, "vsv_kd_form": "aggtail"})
        raise AssertionError("a KD arm with no kd_temperature must not build")
    except ValueError as e:
        assert "kd_temperature" in str(e), f"wrong error: {e}"
        assert "2.0" in str(e), "the message must name the default it is protecting against"

    cfg = mod.build_state_config(
        {**base, "vsv_kd_form": "aggtail", "kd_temperature": 1.0}
    )
    assert cfg.kd_temperature == 1.0 and cfg.vsv_kd_form == "aggtail"
    print("[OK] build_state_config: a KD arm must state kd_temperature")


def test_the_temperature_guard_spares_arms_that_legitimately_use_the_default():
    """It is gated on vsv_kd_lambda for a reason: distill_logits runs rely on the 2.0 default.

    distill_logits baselines may set kd_temperature=2.0 by NOT passing it, and those launches must
    keep building. Same for a plain VSV run with no KD term at all.
    """
    mod = _load_train_script()
    for name, overrides in (
        ("distill_logits baseline", {"distill_logits": True, "kd_alpha": 0.5}),
        ("plain VSV, no KD", {"state_source": "teacher_probs"}),
    ):
        cfg = mod.build_state_config({"model_type": "state_vector", **overrides})
        assert cfg.kd_temperature == 2.0, f"{name}: the 2.0 default must survive"
    print("[OK] build_state_config: the temperature guard spares every arm that relies on the default")


def test_unknown_state_config_key_raises():
    """A TYPO'd `--state_config.*` key must be fatal, not a warning.

    A typo is not a field. If it only logged a warning, the run would proceed on the default:
    `--state_config.kd_temperatur=1.0` would train at the kd_temperature default of 2.0 and
    every comparison downstream would be meaningless while looking clean.
    """
    mod = _load_train_script()

    try:
        mod.build_state_config({"model_type": "state_vector", "kd_temperatur": 1.0})
    except ValueError as e:
        msg = str(e)
        assert "kd_temperatur" in msg, f"the error must NAME the offending key; got: {msg}"
        assert "kd_temperature" in msg, f"the error should suggest the near miss; got: {msg}"
    else:
        raise AssertionError("an unrecognized --state_config.* key must raise, not warn")

    # A key with no near miss still raises, and still names itself.
    try:
        mod.build_state_config({"model_type": "state_vector", "zzz_nonsense": 1})
    except ValueError as e:
        assert "zzz_nonsense" in str(e)
    else:
        raise AssertionError("an unrecognized key with no close match must still raise")

    # Several bad keys are reported together, not one per run.
    try:
        mod.build_state_config(
            {"model_type": "state_vector", "vsv_top_kk": 8, "swiglu_fusionn": True},
        )
    except ValueError as e:
        assert "vsv_top_kk" in str(e) and "swiglu_fusionn" in str(e), (
            f"all offending keys must be reported at once; got: {e}"
        )
    else:
        raise AssertionError("multiple unrecognized keys must raise")
    print("[OK] an unrecognized --state_config.* key raises and names itself")


def test_valid_keys_and_model_type_still_work():
    """The new guard must not break the happy path or the model_type dispatch key."""
    mod = _load_train_script()

    cfg = mod.build_state_config(
        {"model_type": "state_vector", "vsv_top_k": 2048, "swiglu_fusion": True},
    )
    assert cfg.vsv_top_k == 2048 and cfg.swiglu_fusion is True

    # model_type is not a field of the dataclass and must stay exempt.
    assert "model_type" not in {f.name for f in dataclasses.fields(StateVectorConfig)}
    assert mod.build_state_config({"model_type": "state_vector"}) is not None
    # ...and an empty override set is fine.
    assert mod.build_state_config({}) is not None
    print("[OK] valid keys, the model_type exemption and an empty override set all still work")


def main():
    test_every_state_config_field_is_logged()
    test_logged_values_match_the_config()
    test_a_kd_arm_must_state_its_temperature()
    test_the_temperature_guard_spares_arms_that_legitimately_use_the_default()
    test_unknown_state_config_key_raises()
    test_valid_keys_and_model_type_still_work()
    print("\nAll state-config logging tests passed.")


if __name__ == "__main__":
    main()
