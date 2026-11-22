"""Freeze a measurement-only sports driver and an explicit solver probe.

Baseline remains untouched. No source, inferred targets, gains, contact geometry,
materials, or object commands change. Both arms' actual wrists are read back at
every fetch, so an external mount residual can be separated from target lag.
"""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'scripts/validate_sports_scene_replay_isaac.py'
target = ROOT / 'scripts/validate_repair50_mount_convergence_v1_isaac.py'
text = source.read_text(encoding='utf-8')

def replace(old, new):
    global text
    assert text.count(old) == 1, (old, text.count(old))
    text = text.replace(old, new)

replace("a=p.parse_args();", "p.add_argument('--hand-position-iterations',type=int,choices=[16,32],default=16);p.add_argument('--hand-velocity-iterations',type=int,choices=[4,8],default=4);a=p.parse_args();")
replace("articulation.CreateSolverPositionIterationCountAttr(16);articulation.CreateSolverVelocityIterationCountAttr(4)", "articulation.CreateSolverPositionIterationCountAttr(a.hand_position_iterations);articulation.CreateSolverVelocityIterationCountAttr(a.hand_velocity_iterations)")
replace("   # Load physical objects without unrecorded settling or startup integration.", "   observed_wrist_paths=['/World/Robot/'+side+'_wrist_yaw_link' for side in ['left','right']]\n   wrist_observer=world.scene.add(RigidPrim(observed_wrist_paths,name='measured_wrist_observer',reset_xform_properties=False))\n   # Load physical objects without unrecorded settling or startup integration.")
replace("   palm_observer.initialize(view)", "   palm_observer.initialize(view);wrist_observer.initialize(view)\n   result['solver_convergence_probe']=dict(position_iterations=a.hand_position_iterations,velocity_iterations=a.hand_velocity_iterations,scene_solver_type=world.get_physics_context().get_solver_type(),scope='Numerical convergence diagnostic; targets, drive gains and object unchanged',mount_joint_paths=hand_mount_paths)\n   result['solver_convergence_probe']['authored_physics_attributes']={str(v.GetPath()):{attr.GetName():attr.Get() for attr in v.GetAttributes() if ('solver' in attr.GetName().lower() and isinstance(attr.Get(),(int,float,str,bool)))} for v in stage.Traverse() if str(v.GetPath()) in observed_wrist_paths+observed_palm_paths+['/World/Physics']}\n   result['solver_convergence_probe']['fixed_mount_frames']={}\n   for mount_path in hand_mount_paths:\n    joint=UsdPhysics.Joint(stage.GetPrimAtPath(mount_path))\n    result['solver_convergence_probe']['fixed_mount_frames'][mount_path]=dict(body0=[str(x) for x in joint.GetBody0Rel().GetTargets()],body1=[str(x) for x in joint.GetBody1Rel().GetTargets()],local_pos0=list(joint.GetLocalPos0Attr().Get()),local_pos1=list(joint.GetLocalPos1Attr().Get()),local_rot0_wxyz=[float(joint.GetLocalRot0Attr().Get().GetReal()),*map(float,joint.GetLocalRot0Attr().Get().GetImaginary())],local_rot1_wxyz=[float(joint.GetLocalRot1Attr().Get().GetReal()),*map(float,joint.GetLocalRot1Attr().Get().GetImaginary())])")
replace("   measured_palm_positions=[];measured_palm_quaternions=[]", "   measured_palm_positions=[];measured_palm_quaternions=[]\n   measured_wrist_positions=[];measured_wrist_quaternions=[];commanded_wrist_positions=[];commanded_wrist_quaternions=[]\n   wrist_actor_indices=[list(actor.prim_paths).index(path) for path in wrist_observer.prim_paths]")
replace("     actual_pp,actual_pq=palm_observer.get_world_poses()", "     actual_wp,actual_wq=wrist_observer.get_world_poses()\n     measured_wrist_positions.append(actual_wp.copy());measured_wrist_quaternions.append(actual_wq.copy());commanded_wrist_positions.append(target_p[wrist_actor_indices].copy());commanded_wrist_quaternions.append(target_q[wrist_actor_indices].copy())\n     actual_pp,actual_pq=palm_observer.get_world_poses()")
replace("   if feedback:\n    arrays['inferred_finger_joint_names']", "   arrays['measured_wrist_paths']=np.array(wrist_observer.prim_paths);arrays['measured_wrist_positions_m']=np.array(measured_wrist_positions);arrays['measured_wrist_quaternions_wxyz']=np.array(measured_wrist_quaternions);arrays['commanded_wrist_positions_m']=np.array(commanded_wrist_positions);arrays['commanded_wrist_quaternions_wxyz']=np.array(commanded_wrist_quaternions)\n   if feedback:\n    arrays['inferred_finger_joint_names']")
compile(text, str(target), 'exec')
target.write_text(text, encoding='utf-8', newline='\n')
receipt = dict(baseline_path=str(source), baseline_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), derived_path=str(target), derived_sha256=hashlib.sha256(target.read_bytes()).hexdigest(), changes=['optional articulation solver iteration counts', 'actual wrist per-substep telemetry', 'solver and fixed mount frame metadata'], source_arrays_or_timestamps_modified=False)
print(json.dumps(receipt, indent=2))
