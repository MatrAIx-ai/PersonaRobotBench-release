"""The Task 100 scene must give PhysX a movable yaw hinge and a tilt that holds its pose.

Both were measured defects in Isaac Sim 6 (receipts `artifacts/verify/task100-physx-20261125.md`):
a world-to-root-link hinge never moves because PhysX welds the articulation's root link,
and the authored `physxJoint:jointFriction` did not hold the panel against gravity. These
CPU checks read the authored USD so the regression is caught without a simulator.
"""
import json
from pathlib import Path

import pytest

pytest.importorskip("pxr", reason="reading the authored USD needs usd-core")

from pxr import Usd, UsdPhysics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks" / "monitor_adjustment"
SCENE = TASK / "scenes" / "monitor_adjustment.usda"


@pytest.fixture(scope="module")
def stage():
    return Usd.Stage.Open(str(SCENE))


@pytest.fixture(scope="module")
def config():
    return json.loads((TASK / "config" / "task.json").read_text())


def test_yaw_hinge_is_not_the_articulation_root_link(stage):
    """A world-anchored root hinge is welded by PhysX; it needs a static parent body."""
    joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/World/Fixtures/Monitor/Joints/yaw"))
    body0 = [str(target) for target in joint.GetBody0Rel().GetTargets()]
    assert body0, "yaw joint has no parent body: PhysX will weld its link to the world"
    parent = stage.GetPrimAtPath(body0[0])
    assert parent and parent.IsValid(), f"yaw parent {body0[0]} does not exist"
    assert parent.HasAPI(UsdPhysics.RigidBodyAPI), "yaw parent must be a rigid body"


def test_the_anchor_body_is_fixed_to_the_world(stage):
    """A dynamic base body alone leaves the articulation floating.

    Measured in Isaac Sim 6 (task100-yaw-anchor-20261126.md): with only a base body, the whole
    monitor fell 0.29 m in 1 s while both joint DOFs kept their authored angles. The base must
    carry a world fixed joint, and the articulation root must sit on that joint.
    """
    base = stage.GetPrimAtPath("/World/Fixtures/Monitor/Base")
    anchors = [prim for prim in stage.GetPrimAtPath("/World/Fixtures/Monitor").GetChildren()
               if prim.IsA(UsdPhysics.FixedJoint)
               and [str(t) for t in UsdPhysics.FixedJoint(prim).GetBody1Rel().GetTargets()]
               == [str(base.GetPath())]]
    assert anchors, "the anchor body has no world fixed joint: the articulation floats"
    anchor = anchors[0]
    assert not UsdPhysics.FixedJoint(anchor).GetBody0Rel().GetTargets(), (
        "the anchor must attach to the world, not to another body")
    assert anchor.HasAPI(UsdPhysics.ArticulationRootAPI), (
        "the articulation root must sit on the world joint, or PhysX keeps the tree floating")
    roots = [prim for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Fixtures/Monitor"))
             if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert roots == [anchor], f"exactly one articulation root expected, found {[str(p.GetPath()) for p in roots]}"


def test_anchor_body_sits_on_the_hinge_axis(stage):
    from pxr import Gf, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    anchor = cache.GetLocalToWorldTransform(
        stage.GetPrimAtPath("/World/Fixtures/Monitor/Base")).ExtractTranslation()
    link = cache.GetLocalToWorldTransform(
        stage.GetPrimAtPath("/World/Fixtures/Monitor/YawLink")).ExtractTranslation()
    assert (anchor - link).GetLength() < 1e-6, (
        f"anchor {anchor} and yaw link {link} must share the hinge point")


def test_tilt_holds_its_authored_pose_with_a_drive(stage, config):
    drive = UsdPhysics.DriveAPI(
        stage.GetPrimAtPath("/World/Fixtures/Monitor/Joints/tilt"), "angular")
    stiffness = drive.GetStiffnessAttr().Get()
    target = drive.GetTargetPositionAttr().Get()
    assert stiffness and stiffness > 0, (
        "tilt has no hold stiffness; PhysX drops the panel to its joint limit")
    assert target is not None and abs(target - config["fixtures"]["tilt"]["initial"]) < 1e-6
    # Stiff enough to hold the authored panel, soft enough for the robot to move it.
    assert 50.0 <= stiffness <= 1000.0


def test_both_fixtures_hold_their_pose_without_springing_back(stage, config):
    """A friction hinge holds where it is left; a fixed-target spring would undo the push.

    PhysX's joint friction does not hold this panel (measured), so both joints carry a soft
    hold drive whose target follows the measured angle at runtime (`hold_follows`). The
    stiffness must stay low enough for the robot to move the joint, and a fixed target
    would pull the panel back to the authored pose after every push.
    """
    for name in ("yaw", "tilt"):
        drive = UsdPhysics.DriveAPI(
            stage.GetPrimAtPath(f"/World/Fixtures/Monitor/Joints/{name}"), "angular")
        stiffness = drive.GetStiffnessAttr().Get()
        assert stiffness and 0 < stiffness <= 1000.0, (
            f"{name} stiffness {stiffness} outside (0, 1000]: either unheld or unmovable")
        assert config["fixtures"][name].get("hold_follows", True) is True, (
            f"{name} must follow the measured pose, not spring back to a fixed target")


def test_derived_fixture_geometry_matches_the_scene(config):
    """`data/fixtures.json` is what planning and the handle use, so it must match the scene.

    Measured 2026-11-26: after the monitor moved 0.1 m, the cached yaw origin stayed at the
    old pose and the planner aimed at a handle that was no longer there.
    """
    from persona_robot_bench.fixtures import FIXTURES_PATH, extract_fixtures

    cached = json.loads(FIXTURES_PATH.read_text()).get("monitor_adjustment")
    assert cached, "no cached fixture geometry for monitor_adjustment"
    scene = TASK / "scenes" / f"{config.get('scene_name', 'monitor_adjustment')}_g1.usda"
    assert extract_fixtures(scene, config) == cached, (
        "persona_robot_bench/data/fixtures.json is stale for monitor_adjustment")
