"""Open this file in Isaac Sim's Script Editor and click Run while simulating.

Change TARGET_HEIGHT_M to 0.72 to lower the table, or 1.08 to raise it.
This commands the motor directly; the physical button meshes are not wired up.
"""

import omni.timeline
import omni.usd
from pxr import Usd, UsdPhysics

TARGET_HEIGHT_M = 1.08

if not 0.68 <= TARGET_HEIGHT_M <= 1.12:
    raise ValueError("Target surface height must be between 0.68 and 1.12 meters.")

stage = omni.usd.get_context().get_stage()
if stage is None:
    raise RuntimeError("Open the lift-table scene before running this script.")

joint = stage.GetPrimAtPath("/World/LiftTable/HeightJoint")
if not joint.IsValid():
    raise RuntimeError("This is not the lift-table scene. Start: bash run_task.sh --task lift --mode simulate")

drive = UsdPhysics.DriveAPI(joint, "linear")
if not drive:
    raise RuntimeError("The lift-table joint has no linear motor drive.")

# The authored motor origin corresponds to a 0.90 m tabletop surface.
# Keep manual adjustments in the session layer, without changing saved USDs.
with Usd.EditContext(stage, stage.GetSessionLayer()):
    drive.GetTargetPositionAttr().Set(TARGET_HEIGHT_M - 0.90)

print(f"Lift motor commanded to a {TARGET_HEIGHT_M:.2f} m surface height.")
if not omni.timeline.get_timeline_interface().is_playing():
    print("Simulation is paused: press Play to let the motor move the table.")
