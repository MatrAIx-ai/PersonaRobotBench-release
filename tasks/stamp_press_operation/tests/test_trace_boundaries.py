"""Regression tests for derived timestamp boundaries at the native 120 Hz rate."""
import importlib
from pathlib import Path

import pytest

common = importlib.import_module(Path(__file__).resolve().parents[1].name + "._support.evaluation_common")


@pytest.mark.parametrize("shortfall,valid", [(0.0, True), (1e-8, False)])
def test_minimum_duration_uses_arithmetic_tolerance_only(shortfall, valid):
    trace = [{"time_s": .003 + i / 50, "positions_m": {"control": 0.},
              "velocities_m_s": {"control": 0.}} for i in range(51)]
    trace[-1]["time_s"] -= shortfall
    config = {"minimum_duration_s": 1., "max_initial_time_s": .05,
              "max_sample_gap_s": .05, "require_robot_contact": False}
    assert (common.validate_trace(trace, ["control"], config) is None) is valid


def test_settling_window_does_not_gain_a_step_through_subtraction_roundoff():
    trace = [{"time_s": i / 120} for i in range(123)]
    final = common.final_interval(trace, .25)
    assert final[0]["time_s"] == 92 / 120
    assert len(final) == 31
