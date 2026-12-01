"""Task 100's passive joints, measured in a real physics engine on CPU.

Not a task-success check and not Isaac/PhysX: MuJoCo integrates the authored masses,
friction and damping from `config/task.json` and a push against the screen face shows
whether the monitor holds where the robot leaves it. The `gentle` and `firm` cases are a
positive/negative pair — if both held, the fixture would prove nothing.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks" / "monitor_adjustment"
sys.path[:0] = [str(TASK)]

pytest.importorskip("mujoco", reason="the CPU fixture integrates with MuJoCo")

import cpu_fixture  # noqa: E402


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    out = tmp_path_factory.mktemp("task100-physics") / "physics.json"
    config = json.loads((TASK / "config" / "task.json").read_text())
    return cpu_fixture.run(config, out)


def test_every_case_passes_its_verdict(report):
    failed = [name for name, ok in report["verdicts"].items() if not ok]
    assert not failed, f"{failed} failed: {json.dumps(report['cases'], indent=2)}"
    assert report["all_passed"]


def test_gravity_alone_does_not_move_the_panel(report):
    hold = report["cases"]["hold"]
    assert hold["peak_deg"]["yaw"] < 0.5
    assert hold["peak_deg"]["tilt"] < 0.5


def test_the_push_pair_spans_the_friction_threshold(report):
    """A sub-friction push holds; a supra-friction one yields. Both must be true."""
    friction = report["model"]["joint_friction_nm"]
    gentle, firm = report["cases"]["gentle"], report["cases"]["firm"]
    assert gentle["torque_nm"]["max"]["yaw"] < friction["yaw"]
    assert gentle["peak_deg"]["yaw"] < 2.0
    assert firm["torque_nm"]["initial"]["yaw"] > friction["yaw"]
    assert firm["peak_deg"]["yaw"] > 5.0


def test_panel_stays_where_it_was_left(report):
    drift = report["cases"]["settle"]["drift_after_release_deg"]
    assert drift["yaw"] < 1.5 and drift["tilt"] < 1.5


def test_the_fixture_scales_its_masses_from_the_authored_config():
    """A wrong mass would silently change every dynamic result, so pin the total."""
    config = json.loads((TASK / "config" / "task.json").read_text())
    xml = cpu_fixture.build(config)
    import mujoco

    model = mujoco.MjModel.from_xml_string(xml)
    for name, expected in (("yaw", 1.5), ("tilt", 3.0)):
        body = model.body(name).id
        assert model.body_mass[body] == pytest.approx(expected, rel=0.02)


def test_the_cli_reports_failure_for_a_broken_fixture(tmp_path):
    """The command must be able to fail: a welded joint makes `firm` verdict false."""
    config = json.loads((TASK / "config" / "task.json").read_text())
    config["fixtures"]["yaw"]["friction"] = 400.0
    out = tmp_path / "welded.json"
    report = cpu_fixture.run(config, out)
    assert report["verdicts"]["firm_push_yields"] is False
    assert report["all_passed"] is False
