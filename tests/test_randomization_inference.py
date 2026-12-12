"""Tests for src/randomization_inference.py."""
import os
import sys
from itertools import combinations

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from randomization_inference import randomization_pvalue  # noqa: E402

VALUES = {"a": 5.0, "b": 4.0, "c": 3.0, "d": 1.0, "e": 0.0}


def gap(treated):
    other = set(VALUES) - treated
    return (sum(VALUES[k] for k in treated) / len(treated)
            - sum(VALUES[k] for k in other) / len(other))


def test_most_extreme_assignment_gets_the_smallest_p_value():
    p, n = randomization_pvalue(VALUES, {"a", "b", "c"}, gap)
    assert (p, n) == (0.1, 10)


def test_p_value_counts_assignments_at_least_as_extreme():
    observed = abs(gap({"a", "b", "d"}))
    expected = sum(abs(gap(set(c))) >= observed - 1e-9
                   for c in combinations("abcde", 3)) / 10
    assert randomization_pvalue(VALUES, {"a", "b", "d"}, gap)[0] == expected


def test_repeated_cluster_labels_are_counted_once():
    assert randomization_pvalue(list(VALUES) * 3, {"a", "b", "c"}, gap)[1] == 10


@pytest.mark.parametrize("treated", [set(), set(VALUES), {"z"}])
def test_invalid_treated_set_is_rejected(treated):
    with pytest.raises(ValueError):
        randomization_pvalue(VALUES, treated, gap)
