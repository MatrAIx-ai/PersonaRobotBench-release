"""Press trajectory adversaries, including transient and interrupted threshold hits."""

import pytest

from stamp_press_operation.task_logic import evaluate


def press_trace(depth=0.027, hold=0.4, extra_hold=False):
    start, ramp = 0.3, 0.2
    end = start + ramp + hold
    samples = []
    for i in range(int((end + ramp + 0.8) * 100) + 1):
        t = i / 100
        if t < start:
            p, v = 0.0, 0.0
        elif t < start + ramp:
            p, v = depth * (t - start) / ramp, depth / ramp
        elif t <= end:
            p, v = depth, 0.0
        elif t < end + ramp:
            p, v = depth * (1 - (t - end) / ramp), -depth / ramp
        else:
            p, v = 0.0, 0.0
        samples.append({"time_s": t, "positions_m": {"press": max(0.0, p)}, "velocities_m_s": {"press": v}, "robot_contact": start <= t <= end + ramp})
    return samples


@pytest.mark.parametrize("persona,depth,hold", [("A", 0.027, 0.4), ("B", 0.055, 1.2)])
def test_matching_cycle_passes_and_counterpart_fails(persona, depth, hold):
    trace = press_trace(depth, hold)
    report = evaluate(trace, persona)
    assert report["success"], report
    assert not evaluate(trace, "B" if persona == "A" else "A")["success"]
    assert report["metrics"]["peak_spring_reaction_estimate_n"] == pytest.approx(depth * 200)


@pytest.mark.parametrize("depth,hold", [(0.027, 0.01), (0.027, 1.0), (0.045, 0.4), (0.090, 0.4)])
def test_a_rejects_spike_overlong_wrong_depth_and_overtravel(depth, hold):
    assert not evaluate(press_trace(depth, hold), "A")["success"]


def test_interrupted_b_dwell_cannot_be_accumulated():
    trace = press_trace(0.055, 1.4)
    for sample in trace:
        if 1.1 <= sample["time_s"] <= 1.3:
            sample["positions_m"]["press"] = 0.04
    report = evaluate(trace, "B")
    assert not report["success"]
    assert report["metrics"]["longest_continuous_dwell_s"] < 1.0


def test_multiple_a_dwells_cannot_bypass_upper_duration():
    trace = press_trace(0.027, 1.0)
    for sample in trace:
        if 0.95 <= sample["time_s"] <= 1.02:
            sample["positions_m"]["press"] = 0.017
    report = evaluate(trace, "A")
    assert report["checks"]["persona_continuous_dwell"]
    assert not report["checks"]["persona_total_dwell_limit"]
    assert not report["success"]


def test_no_release_and_second_press_fail():
    trace = press_trace()
    for sample in trace[-30:]:
        sample["positions_m"]["press"] = 0.027
        sample["robot_contact"] = True
    assert not evaluate(trace, "A")["success"]
    trace = press_trace()
    for sample in trace:
        if 1.3 <= sample["time_s"] <= 1.4:
            sample["positions_m"]["press"] = 0.02
            sample["robot_contact"] = True
    assert len(evaluate(trace, "A")["metrics"]["cycles"]) == 2
    assert not evaluate(trace, "A")["success"]


def test_contact_free_motion_does_not_count():
    trace = press_trace()
    for sample in trace:
        sample["robot_contact"] = False
    assert not evaluate(trace, "A")["success"]


def test_nan_and_nonmonotonic_traces_fail_closed():
    trace = press_trace()
    trace[40]["positions_m"]["press"] = float("nan")
    assert not evaluate(trace, "A")["valid_trace"]
    trace = press_trace()
    trace[40]["time_s"] = 0.01
    assert not evaluate(trace, "A")["valid_trace"]
