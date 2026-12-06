"""End-to-end test of src/did_regression.py on synthetic prices (no network)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
pytest.importorskip("openpyxl")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from config import ASSETS, EVENTS_FILE  # noqa: E402
from did_regression import load_escalations, main  # noqa: E402
from stats_tests import stars  # noqa: E402


def write_prices(folder):
    rng = np.random.default_rng(1)
    days = pd.date_range("2019-01-01", "2021-12-31", freq="D")
    for asset in ASSETS:
        pd.DataFrame({"date": days, "volume": np.exp(10 + rng.normal(0, 0.1, len(days)))}
                     ).to_csv(folder / f"{asset}.csv", index=False)


def write_events(path):
    pd.DataFrame({
        "Date": ["2016-01-01", "2020-06-01", "2020-09-01", "2020-10-01"],
        "Direction": ["Escalation", "Escalation", "De-escalation", "Escalation"],
        "Keep in\nSample?": ["KEEP", "KEEP", "KEEP", "EXCLUDE"],
    }).to_excel(path, sheet_name="Events Table", index=False)


def test_main_estimates_identified_events_and_saves_table(tmp_path, capsys):
    write_prices(tmp_path)
    write_events(tmp_path / "events.xlsx")
    table, pooled = main(tmp_path, tmp_path / "events.xlsx", tmp_path / "out")
    assert [str(d) for d in table["event_date"]] == ["2020-06-01"]
    assert pooled["n_clusters"] == 5
    assert abs(pooled["beta_did"]) < 0.1
    assert "2016-01-01" in capsys.readouterr().out
    saved = pd.read_csv(tmp_path / "out" / "did_results.csv", keep_default_na=False)
    assert len(saved) == 1
    # stars follow the Webb wild bootstrap p-value, the normal-reference stars sit beside them
    assert saved.loc[0, "sig"] == stars(saved.loc[0, "p_value_wild"])
    assert saved.loc[0, "sig_normal"] == stars(saved.loc[0, "p_value"])


def test_published_events_file_has_the_thesis_escalations():
    assert len(load_escalations(EVENTS_FILE)) == 32
