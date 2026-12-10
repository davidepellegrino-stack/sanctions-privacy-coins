"""Tests for src/run_all.py: step order, argument passing and failure reporting."""
import glob
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import run_all  # noqa: E402

SRC = os.path.join(os.path.dirname(__file__), "..", "src")


def install_fakes(monkeypatch, calls, failing=None):
    for name, _ in run_all.STEPS:
        def fake_main(*args, _name=name):
            calls.append((_name, args))
            if _name == failing:
                raise ValueError("boom")
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(main=fake_main))
    fetch = types.SimpleNamespace(fetch_all=lambda folder: calls.append(("fetch", (folder,))))
    monkeypatch.setitem(sys.modules, "fetch_data", fetch)


def test_every_script_with_a_main_is_a_step():
    scripts = {os.path.basename(p)[:-3] for p in glob.glob(os.path.join(SRC, "*.py"))}
    with_main = set()
    for name in scripts - {"run_all"}:
        text = open(os.path.join(SRC, name + ".py")).read()
        if "\ndef main(" in text and "__main__" in text:
            with_main.add(name)
    assert with_main == {name for name, _ in run_all.STEPS}


def test_runs_steps_in_order_and_passes_paths(monkeypatch, capsys):
    calls = []
    install_fakes(monkeypatch, calls)
    run_all.main("d", "e.xlsx", "o", fetch=False)
    assert [c[0] for c in calls] == [name for name, _ in run_all.STEPS]
    args = dict(calls)
    assert args["descriptive_stats"] == ("d", "o")  # no events file for the descriptive tables
    assert args["did_regression"] == ("d", "e.xlsx", "o")
    assert "All 7 steps finished" in capsys.readouterr().out


def test_fetch_runs_first_unless_skipped(monkeypatch):
    calls = []
    install_fakes(monkeypatch, calls)
    run_all.main("d", "e.xlsx", "o", fetch=True)
    assert calls[0] == ("fetch", ("d",))


def test_failure_names_the_step_and_stops(monkeypatch):
    calls = []
    install_fakes(monkeypatch, calls, failing="caar")
    with pytest.raises(RuntimeError, match="step 'caar' failed: boom"):
        run_all.main("d", "e.xlsx", "o", fetch=False)
    assert [c[0] for c in calls][-1] == "caar"
    assert "did_regression" not in [c[0] for c in calls]
