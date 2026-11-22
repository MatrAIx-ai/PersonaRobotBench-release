"""Offline structural checks for the new runnable package surfaces."""
import hashlib
import importlib
import json
import math
from pxr import Usd, UsdGeom, UsdPhysics
from scripts.task_registry import resolve_task
from scripts.background_paths import scene_path


def checks_for(logic):
    root, config = logic.ROOT, logic.CONFIG
    checks = {}
    robot_config = logic.read_config('robot.json')
    stage = Usd.Stage.Open(str(scene_path(root)))
    robot = stage.GetPrimAtPath('/World/Robot')
    checks['registry_number'] = resolve_task(config['task_id']) == root.name
    checks['registry_key'] = resolve_task(root.name) == root.name
    checks['metres_z_up'] = UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == 'Z'
    checks['robot_model'] = robot_config['model'] == 'Unitree G1' and robot_config['target_isaac_sim'] == '6.0'
    checks['three_finger_hands'] = all(robot.GetVariantSets().GetVariantSelection(side+'_hand') == 'ThreeFinger' for side in ('left','right'))
    checks['43_robot_joints'] = sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot)) == 43
    checks['one_robot_articulation'] = sum(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in Usd.PrimRange(robot)) == 1
    anchor = UsdPhysics.FixedJoint(stage.GetPrimAtPath('/World/Robot/TaskBaseAnchor'))
    checks['fixed_pelvis'] = list(map(str,anchor.GetBody1Rel().GetTargets())) == ['/World/Robot/pelvis']
    pos = UsdGeom.XformCache().GetLocalToWorldTransform(robot).ExtractTranslation()
    checks['robot_mount'] = math.dist(pos, robot_config['mount']['position']) < 1e-6
    checks['physics_scene'] = bool(UsdPhysics.Scene(stage.GetPrimAtPath('/World/PhysicsScene')))
    checks['cameras'] = all(stage.GetPrimAtPath('/World/Cameras/'+n).IsA(UsdGeom.Camera) for n in ('Overview','TopDown'))
    bindings = logic.read_config('runtime.json')['measurements']
    cache = UsdGeom.XformCache()
    from pxr import Gf
    for name, cfg in config['objects'].items():
        if name in bindings:
            binding = bindings[name]
            prim = stage.GetPrimAtPath(binding['body'])
            position = cache.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(*binding['offset']))
            checks['measurement_reset_'+name] = math.dist(position,cfg['initial_position']) < 1e-6
        else:
            prim = stage.GetPrimAtPath(cfg['prim_path'])
        checks['rigid_'+name] = prim.HasAPI(UsdPhysics.RigidBodyAPI)
        checks['mass_'+name] = UsdPhysics.MassAPI(prim).GetMassAttr().Get() > 0
        checks['contact_reporting_'+name] = 'PhysxContactReportAPI' in prim.GetMetadata('apiSchemas').GetAppliedItems()
    for persona in logic.PERSONAS:
        goal = Usd.Stage.Open(str(scene_path(root,persona)))
        checks['goal_robot_'+persona] = bool(goal.GetPrimAtPath('/World/Robot/pelvis'))
        plan = importlib.import_module(root.name+'.plan_task').plan(persona)
        checks['plan_'+persona] = (plan['preferences'] == logic.PERSONAS[persona]['preferences'] and
                                  plan['execution_status'] == 'plan_only_requires_grasp_and_motion_controller' and bool(plan['actions']))
    # Verify actual reused bytes rather than merely the presence of a manifest.
    # The G1 cache is shared with tasks/shared_desk, as for the other packages under tasks/.
    vendor_root = root.parent/'shared_desk'
    manifest = json.loads((vendor_root/'assets/vendor/provenance.json').read_text())
    checks['vendor_hashes'] = all(hashlib.sha256((vendor_root/row['path']).read_bytes()).hexdigest() == row['sha256'] for row in manifest['files'])
    checks['license'] = (vendor_root/'assets/vendor/LICENSE.unitree').is_file()
    checks['package_files'] = all((root/name).is_file() for name in ('run_task.py','isaac_task.py','scene_state.py','smoke_policy.py','requirements-preview.txt','THIRD_PARTY_NOTICES.md'))
    return checks
