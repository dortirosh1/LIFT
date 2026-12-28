"""Tests for the $OLMO_CANCEL_FILE remote stop switch in Trainer.check_if_cancelled().

The switch lets a running job be told "stop this experiment" without being killed. It has to
be exercised without a Trainer, which
would need a model, an optimizer, a dataloader and a process group -- so the tests call the
unbound method against a stub and patch the two module-level helpers that reach for torch
distributed. That keeps the thing under test the real branch logic in train.py.
"""

import os
from types import SimpleNamespace

import pytest

from olmo.train import Trainer


@pytest.fixture
def stub(monkeypatch):
    """A minimal object check_if_cancelled() can run against, with every OTHER cancel path off.

    time_limit=None and early_stopping_factor=None so nothing but the file (or the W&B branch,
    which needs wandb.run) can trip; if a test sees should_cancel it came from the file.
    """
    monkeypatch.setattr("olmo.train.get_global_rank", lambda: 0)
    monkeypatch.setattr("olmo.train.synchronize_flag", lambda flag, device: flag)
    monkeypatch.setattr("olmo.train.synchronize_value", lambda value, device: value)
    return SimpleNamespace(
        cfg=SimpleNamespace(
            time_limit=None,
            early_stopping_factor=None,
            extra_steps_after_cancel=10,
            scheduler=SimpleNamespace(t_warmup=100),
        ),
        _start_time=0.0,
        global_step=200,
        cur_train_loss=3.0,
        min_train_loss=3.0,
        device="cpu",
    )


def test_no_env_var_means_no_cancel(stub, monkeypatch):
    monkeypatch.delenv("OLMO_CANCEL_FILE", raising=False)
    assert Trainer.check_if_cancelled(stub) == (False, 0)


def test_env_var_set_but_file_absent_means_no_cancel(stub, monkeypatch, tmp_path):
    # The steady state of every run: the variable is always exported, the file almost never
    # exists. A bug here would cancel every run at its first cancel check.
    monkeypatch.setenv("OLMO_CANCEL_FILE", str(tmp_path / "nope"))
    assert Trainer.check_if_cancelled(stub) == (False, 0)


def test_file_present_cancels_with_extra_steps(stub, monkeypatch, tmp_path):
    cancel_file = tmp_path / "243_vsv_temp_1p8"
    cancel_file.write_text("dominated by T=1.2\n")
    monkeypatch.setenv("OLMO_CANCEL_FILE", str(cancel_file))

    canceled, extra_steps = Trainer.check_if_cancelled(stub)

    assert canceled is True
    # The extra steps are what make the stop clean rather than abrupt: the loop keeps going for
    # 10 more steps, then exits through the path that writes the final checkpoint.
    assert extra_steps == stub.cfg.extra_steps_after_cancel


def test_empty_file_still_cancels(stub, monkeypatch, tmp_path):
    # `touch` is the documented way to trigger it, so a zero-byte file must work. Reading the
    # file for a reason string must never become load-bearing.
    cancel_file = tmp_path / "empty"
    cancel_file.touch()
    monkeypatch.setenv("OLMO_CANCEL_FILE", str(cancel_file))
    assert Trainer.check_if_cancelled(stub)[0] is True


def test_directory_is_not_a_cancel(stub, monkeypatch, tmp_path):
    # If the variable points at a directory (for example a directory of per-run cancel files with
    # an empty run name), the path exists on every run. os.path.exists() is true for
    # directories, so the check must be os.path.isfile().
    monkeypatch.setenv("OLMO_CANCEL_FILE", str(tmp_path))
    assert Trainer.check_if_cancelled(stub) == (False, 0)


def test_non_zero_rank_does_not_stat_the_file(stub, monkeypatch, tmp_path):
    """Only rank 0 touches shared storage; the others learn the decision from synchronize_flag.

    The check runs periodically on every rank for the life of the run, and the file lives on a
    shared filesystem, so only one rank should stat it.
    """
    cancel_file = tmp_path / "cancel_me"
    cancel_file.touch()
    monkeypatch.setenv("OLMO_CANCEL_FILE", str(cancel_file))
    monkeypatch.setattr("olmo.train.get_global_rank", lambda: 1)

    stat_calls = []
    real_isfile = os.path.isfile
    monkeypatch.setattr("os.path.isfile", lambda p: stat_calls.append(p) or real_isfile(p))

    # synchronize_flag is the real broadcast in a real run; here rank 1 just reports what it was
    # given, which is False because it never looked.
    assert Trainer.check_if_cancelled(stub) == (False, 0)
    assert str(cancel_file) not in stat_calls


def test_cancel_file_wins_over_time_limit(stub, monkeypatch, tmp_path):
    # Both would cancel, but they carry different reasons into the log, and an operator reading
    # "cancel file" vs "time limit reached" is reading the difference between a decision and an
    # accident. The file is checked first for exactly that reason.
    import time as _time

    cancel_file = tmp_path / "cancel_me"
    cancel_file.touch()
    monkeypatch.setenv("OLMO_CANCEL_FILE", str(cancel_file))
    stub.cfg.time_limit = 1.0
    stub._start_time = _time.time() - 10_000

    canceled, extra_steps = Trainer.check_if_cancelled(stub)
    assert (canceled, extra_steps) == (True, 10)
