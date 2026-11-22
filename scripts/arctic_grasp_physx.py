#!/usr/bin/env python3
"""Measured ARCTIC mounted-hand controls and guarded Astra skill execution.

Physical controls cover exact registered B06 grab clips in an authored mounted hand
fixture. Objects remain passive after the recorded source-state reset; only
robot motor targets change during execution. no_action/close_hand are scripted
controls. Astra mode requires the guarded supervisor's frozen permit
and executes receipt-verified model actions through the same motor primitives.
Task, fixture, source-reconstruction and persona evidence remain separate.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:sys.path.insert(0,str(Path(__file__).resolve().parent))
import arctic_grab_registry as grab_registry
SCOPE = 'AUTHORED_CARTESIAN_MOUNTED_SHARPA_PASSIVE_BOX_CONTACT_PROTOTYPE'
SUPPORTED = {n:grab_registry.SUPPORTED[n] for n in grab_registry.CANDIDATES}
SOURCE_SHA256 = {n:grab_registry.SOURCE_SHA256[n] for n in SUPPORTED}
DT = 1 / 240
EXECUTION_DEPENDENCIES = (
    'scripts/arctic_policy_env.py','scripts/arctic_autonomous_policy.py',
    'scripts/v2d_autonomous_policy.py','scripts/v2d_contact_astra_policy.py',
    'persona_robot_bench/external_controller.py','scripts/arctic_grasp_measurements.py',
    'scripts/arctic_trace_io.py',
    'scripts/arctic_motor_skills.py',
    'scripts/arctic_grab_registry.py','scripts/arctic_grasp_quality.py',
    'scripts/v2d_profile_handoff.py',
)
if os.environ.get('PRB_ARCTIC_REGISTRY_B05')=='1':
    EXECUTION_DEPENDENCIES+=('scripts/arctic_grab_registry_b05.py',)
if os.environ.get('PRB_ARCTIC_USE_B05')=='1':
    EXECUTION_DEPENDENCIES+=tuple(d for d in ('scripts/arctic_grab_registry_b05.py','scripts/arctic_use_subaction_b05.py') if d not in EXECUTION_DEPENDENCIES)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def create_sdk_app(factory, configuration, *, experience):
    """Keep parsed task flags out of Kit's independent command-line parser.

    main() has already consumed every argument with parse_args(). Kit settings
    are supplied explicitly in configuration/extra_args instead. Restore the
    original argument list even when SDK startup raises or changes its list.
    """
    original_argv = sys.argv
    sys.argv = original_argv[:1]
    try:
        return factory(configuration, experience=experience)
    finally:
        sys.argv = original_argv


def run_bounded_astra_loop(environment, planner, runner, *, max_actions, max_sim_seconds):
    """Finalize an exhausted decision budget using the last measured state.

    The shared planner raises before issuing an additional request when its
    decision budget is exhausted. That is a terminal policy condition, like
    the shared loop's action/time-budget returns, rather than an SDK failure.
    Do not add a hold, action, fallback or inference while finalizing. Every
    other exception still propagates to the worker's error report.
    """
    try:
        return runner(environment, planner, max_actions=max_actions,
                      max_sim_seconds=max_sim_seconds)
    except RuntimeError as exc:
        limit = getattr(planner, 'max_decisions', None)
        if (type(exc) is not RuntimeError or
                str(exc) != 'Astra decision budget exhausted; no scripted fallback' or
                type(limit) is not int or limit <= 0 or
                len(planner.decisions) != limit):
            raise
        return {'status': 'decision_budget_exhausted'}


def read_motor_waypoints(path, workspace_limit):
    """Freeze explicit bounded robot-motor waypoints, never object states."""
    path=Path(path).resolve();raw=path.read_bytes();data=json.loads(raw)
    if (not isinstance(data,dict) or set(data)!={'schema_version','waypoints'}
            or data['schema_version']!='arctic.motor_waypoints/1'
            or not isinstance(data['waypoints'],list) or not 1<=len(data['waypoints'])<=8):
        raise ValueError('Expected 1–8 explicit Cartesian motor waypoints')
    for row in data['waypoints']:
        if not isinstance(row,dict) or set(row)!={'offset_xyz_m','duration_s'}:
            raise ValueError('Only robot motor displacement and duration are accepted')
        xyz,duration=row['offset_xyz_m'],row['duration_s']
        finite=lambda x:type(x) in (int,float) and math.isfinite(x)
        if (not isinstance(xyz,list) or len(xyz)!=3
                or not all(finite(x) and abs(x)<=workspace_limit for x in xyz)
                or not finite(duration) or not 1.<=duration<=15.):
            raise ValueError('Motor waypoint is nonfinite or outside declared workspace/duration bounds')
    return {'file':str(path),'sha256':hashlib.sha256(raw).hexdigest(),
            'semantics':'absolute XYZ carriage motor displacements from reset mount frame',
            'waypoints':data['waypoints']}


def hand_contact_filters(hand_paths, selected, support, palm, thumb):
    """Explicit rigid-body filters; no ancestry union or contact aggregation."""
    paths=list(hand_paths)
    if (len(set(paths))!=len(paths) or support in paths
            or any(p not in paths for p in (selected,palm,thumb)) or selected==thumb):
        raise ValueError('Measured hand filters require explicit distinct native body identities')
    filters=[selected,support,palm,thumb]
    filters.extend(path for path in paths if path not in filters)
    return filters,{path:filters.index(path) for path in paths}


def scripted_interface_actions(args):
    """Explicit physical controls for the callback interface; never model data."""
    if getattr(args,'control_plan',None) is not None:
        if args.mode!='close_hand':raise ValueError('Explicit motor controls require close_hand mode')
        return json.loads(json.dumps(args.control_plan['actions']))
    if args.mode=='no_action':return [{'skill':'hold','duration_s':2.},{'skill':'done'}]
    if args.mode!='close_hand' or not args.neutral_preshape:
        raise ValueError('Callback controls require explicit no-action or neutral-preshape control mode')
    actions=[{'skill':'open_hand','duration_s':2.}]
    if args.approach_plan:
        actions.extend({'skill':'move_fixture',**row} for row in args.approach_plan['waypoints'])
    elif any((args.approach_x,args.approach_y,args.approach_z)):
        actions.append({'skill':'move_fixture','offset_xyz_m':[args.approach_x,args.approach_y,args.approach_z],
                        'duration_s':args.approach_duration})
    if any(a.get('duration_s',0)>5. for a in actions):
        raise ValueError('Callback motor primitives have a five-second per-action limit')
    return actions+[{'skill':'close_hand','duration_s':2.},{'skill':'done'}]


def read_control_actions(path,workspace_limit,capabilities):
    """Freeze explicit hardware commands for zero-model controls only."""
    from arctic_autonomous_policy import response_schema
    from persona_robot_bench.external_controller import _validate,ControllerError
    path=Path(path).resolve();raw=path.read_bytes();plan=json.loads(raw)
    if (not isinstance(plan,dict) or set(plan)!={'schema_version','actions'}
            or plan['schema_version']!='arctic.scripted_motor_control/1'
            or not isinstance(plan['actions'],list) or not 1<=len(plan['actions'])<=80):
        raise ValueError('Expected an explicit scripted_motor_control/1 action list')
    actions=plan['actions'];schema=response_schema(workspace_limit,motor_capabilities=capabilities)
    action_schema=schema['properties']['steps']['items']['properties']['action']
    try:
        for action in actions:_validate(action,action_schema,'control.action')
    except ControllerError as exc:raise ValueError('Invalid explicit motor control action: '+str(exc)) from exc
    from arctic_motor_skills import validated_hand_commands
    for action in actions:
        if action['skill']=='command_hand_joints':
            validated_hand_commands(action['joints'],capabilities['finger_joint_limits_rad'])
    if actions[-1].get('skill')!='done' or any(a.get('skill')=='done' for a in actions[:-1]):
        raise ValueError('Explicit motor controls require exactly one final done action')
    if sum(a.get('duration_s',0.) for a in actions)+2.>180.:
        raise ValueError('Explicit motor controls exceed the policy simulation budget including terminal hold')
    return {'file':str(path),'sha256':hashlib.sha256(raw).hexdigest(),
            'schema_version':plan['schema_version'],'actions':actions}


def decision_budget_exhausted(error,decisions,max_decisions):
    """True only for the planner's own refusal after every frozen decision was used.

    The policy made no terminal done. The final state is still measured and scored
    from the raw tail, with no added motor command or scripted fallback.
    """
    return (isinstance(error,RuntimeError) and 'decision budget exhausted' in str(error)
            and type(decisions) is int and decisions>=max_decisions)


def scope_for(number):
    if number not in SUPPORTED:raise ValueError('Only exact unblocked registered B06 grab clips are supported')
    return 'AUTHORED_CARTESIAN_MOUNTED_SHARPA_PASSIVE_'+SUPPORTED[number][1].upper()+'_CONTACT_PROTOTYPE'


def validate_frozen_source_profile(contract, number, root=ROOT):
    """Bind optional public context to the permit before SDK/model startup."""
    root=Path(root)
    if contract.get('profile_handoff') is None:
        if (root/'profile_policy_input.json').exists():
            raise ValueError('Unrecorded source-profile input is not authorized by this contract')
        return None
    metadata=contract['profile_handoff']
    if set(metadata['binding_files'])!={'motion_player/index.json','manifests/arctic.json'}:
        raise ValueError('Unexpected frozen ARCTIC source-profile binding files')
    prepared_context=json.loads((root/'prepared.json').read_text())
    if prepared_context!={'profile_handoff':metadata}:
        raise ValueError('Frozen source-profile preparation metadata differs from contract')
    relative=['profile_policy_input.json','prepared.json',
              *['profile_binding/'+name for name in metadata['binding_files']]]
    for name in relative:
        path=root/name
        expected_file=contract.get('frozen_files',{}).get('job/'+name,{})
        if (path.resolve()!=path.absolute() or not path.is_file() or
                str(path)!=expected_file.get('path') or sha(path)!=expected_file.get('sha256') or
                path.stat().st_size!=expected_file.get('bytes')):
            raise ValueError('Frozen source-profile input changed: '+name)
    from v2d_profile_handoff import attach_public_handoff
    result=attach_public_handoff({'clip_id':number},root)
    if result is None:
        raise ValueError('Frozen source-profile handoff is missing')
    return result


def model_contract(args):
    """Require the guarded supervisor's exact frozen model permit before SDK."""
    scope_for(args.number)
    if os.getenv('PRB_ISAAC_LOCK_HELD')!='1':raise ValueError('Astra worker requires its supervisor-held shared GPU lock')
    path=args.out.parent/'contract.json';contract=json.loads(path.read_text())
    canonical=json.dumps(contract,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    digest=hashlib.sha256(canonical).hexdigest()
    if digest!=args.frozen_contract_sha256:raise ValueError('Frozen model contract digest mismatch')
    permit=contract.get('model_inference',{})
    expected={'model':'gpt-6-astra','reasoning_effort':'medium','max_decisions':args.max_decisions,
              'max_actions':args.max_actions,'max_sim_seconds':args.max_sim_seconds,
              'planner_timeout':args.planner_timeout}
    if (permit.get('permitted') is not True or any(permit.get(k)!=v for k,v in expected.items())
            or any(type(permit.get(k)) is bool for k in ('max_decisions','max_actions','max_sim_seconds','planner_timeout'))):
        raise ValueError('Frozen model permit/model/effort/budget differs from this worker')
    if contract.get('source_hashes',{}).get('scripts/arctic_grasp_physx.py')!=sha(__file__):
        raise ValueError('Frozen model permit belongs to a different driver revision')
    if contract.get('number')!=args.number:
        raise ValueError('Frozen model permit belongs to a different source clip')
    identity=contract.get('source_identity',{})
    if (identity.get('number')!=args.number or identity.get('sample_id')!=SUPPORTED[args.number][0]):
        raise ValueError('Frozen model permit source identity differs')
    for dependency in EXECUTION_DEPENDENCIES:
        if dependency.startswith('scripts/') and contract.get('source_hashes',{}).get(dependency)!=sha(ROOT/dependency):
            raise ValueError('Frozen model execution dependency differs: '+dependency)
    validate_frozen_source_profile(contract,args.number)
    if args.prepared_scene is None:raise ValueError('Frozen model permit requires its exact prepared fixture')
    prepared=Path(args.prepared_scene)
    if (sha(prepared/'initial.usda')!=contract.get('prepared_scene_sha256')
            or sha(prepared/'scene.json')!=contract.get('prepared_spec_sha256')):
        raise ValueError('Frozen model permit prepared fixture bytes differ')
    spec=json.loads((prepared/'scene.json').read_text())
    if (spec.get('number')!=args.number or spec.get('source',{}).get('source_sha256')!=SOURCE_SHA256[args.number]
            or spec.get('source',{}).get('source_sample',{}).get('sample_id')!=SUPPORTED[args.number][0]):
        raise ValueError('Frozen model permit prepared numerical source differs')
    caps=spec.get('motor_capabilities');grasp={'grasp_object_part':spec.get('grasp_object_part'),
                                            'grasp_object_body':spec.get('grasp_object_body')}
    if (contract.get('motor_capabilities')!=caps or contract.get('grasp_binding')!=grasp
            or contract.get('physical_quality_contract')!=spec.get('physical_quality_contract')
            or grasp['grasp_object_part']!=args.grasp_object_part
            or bool(caps and caps.get('wrist_enabled'))!=args.enable_wrist_rotation
            or spec.get('solver_configuration',{}).get('profile')!=args.solver_profile
            or contract.get('parameters',{}).get('solver_profile')!=args.solver_profile):
        raise ValueError('Frozen model motor/part/solver/quality declaration differs')
    return {'file':str(path),'canonical_sha256':digest,'model':'gpt-6-astra',
            'reasoning_effort':'medium','permit_checked_before_sdk':True}


def owned_collision_vertices(stage, prim, body_paths):
    """Freeze native collider geometry in its actual owning rigid-body frame."""
    from pxr import Usd,UsdGeom,UsdPhysics,Gf
    cache=UsdGeom.XformCache();result={p:[] for p in body_paths}
    for p in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or not p.HasAPI(UsdPhysics.CollisionAPI):continue
        owner=p
        while owner and str(owner.GetPath()) not in result:owner=owner.GetParent()
        if not owner:raise ValueError('Native collider lacks an explicitly measured rigid-body owner')
        transform=cache.GetLocalToWorldTransform(p)*cache.GetLocalToWorldTransform(owner).GetInverse()
        result[str(owner.GetPath())].extend([list(transform.Transform(Gf.Vec3d(*v)))
                 for v in UsdGeom.Mesh(p).GetPointsAttr().Get()])
    return result


def source_binding(root, number):
    """Use the exact registry's pinned native identity and asset contract."""
    scope_for(number)
    return grab_registry.source_binding(root,number)


def first_state(root=ROOT, number=406):
    """Resolve only the exact registry-bound first frame; never a future state."""
    scope_for(number)
    return grab_registry.first_state(root,number)


def authored_static_table_geometry(stage, table_top, body='/World/Table'):
    """Read exact authored Cube geometry; do not modify USD or claim live pose."""
    import itertools
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    prim=stage.GetPrimAtPath(body)
    if (UsdGeom.GetStageMetersPerUnit(stage)!=1. or UsdGeom.GetStageUpAxis(stage)!='Z'
            or not prim or not prim.IsA(UsdGeom.Cube) or not prim.HasAPI(UsdPhysics.CollisionAPI)
            or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            or not prim.HasAPI(UsdPhysics.RigidBodyAPI)
            or not UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()):
        raise ValueError('Authored table requires meter/Z-up static collision Cube')
    size=float(UsdGeom.Cube(prim).GetSizeAttr().Get())
    if not np.isfinite(size) or size<=0:raise ValueError('Positive authored Cube size required')
    if UsdGeom.Cube(prim).GetSizeAttr().GetNumTimeSamples()>0:
        raise ValueError('Authored static table size cannot be time varying')
    ancestor=prim
    while ancestor and not ancestor.IsPseudoRoot():
        if ancestor!=prim and ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError('Authored static table cannot have a rigid-body ancestor')
        for op in UsdGeom.Xformable(ancestor).GetOrderedXformOps():
            if op.GetAttr().GetNumTimeSamples()>0:
                raise ValueError('Authored static table transforms cannot be time varying')
            if op.GetOpType()==UsdGeom.XformOp.TypeScale:
                scale=np.asarray(op.Get(),dtype=float)
                if scale.shape!=(3,) or not np.isfinite(scale).all() or np.any(scale<=0):
                    raise ValueError('Positive finite authored table scales required')
        ancestor=ancestor.GetParent()
    for candidate in stage.Traverse():
        if candidate.IsA(UsdPhysics.Joint):
            joint=UsdPhysics.Joint(candidate)
            if body in {str(path) for path in [*joint.GetBody0Rel().GetTargets(),*joint.GetBody1Rel().GetTargets()]}:
                raise ValueError('Authored static table cannot be connected to an actuated joint')
    matrix=UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    basis=np.column_stack([np.asarray(matrix.TransformDir(Gf.Vec3d(*axis)))
                           for axis in np.eye(3)])
    scale=np.linalg.norm(basis,axis=0)
    if not np.isfinite(basis).all() or np.any(scale<=0):raise ValueError('Invalid table world transform')
    rotation=basis/scale
    if (not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-9,rtol=0)
            or abs(np.linalg.det(rotation)-1.)>1e-9):
        raise ValueError('Table geometry requires proper rigid rotation without shear/reflection')
    position=np.asarray(matrix.ExtractTranslation())
    world=np.asarray([matrix.Transform(Gf.Vec3d(*corner))
                      for corner in itertools.product([-size/2,size/2],repeat=3)])
    local=(world-position)@rotation
    lo,hi=world.min(0),world.max(0)
    bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']).ComputeWorldBound(prim).ComputeAlignedRange()
    if (not np.allclose(lo,bbox.GetMin(),atol=1e-9,rtol=0)
            or not np.allclose(hi,bbox.GetMax(),atol=1e-9,rtol=0)
            or not math.isfinite(table_top) or abs(float(hi[2])-table_top)>1e-9):
        raise ValueError('Composed authored table corners/BBox/top disagree')
    return {'schema_version':'arctic.authored_table_geometry/1','body':body,'primitive_type':'Cube',
            'collider_points_body_m':local.tolist(),
            'body_pose_world_at_build':{'position_m':position.tolist(),
                'quaternion_wxyz':Rotation.from_matrix(rotation).as_quat(scalar_first=True).tolist()},
            'world_aabb_at_build':{'minimum_m':lo.tolist(),'maximum_m':hi.tolist()},
            'source':'exact authored /World/Table collision cube and transform'}


def build_scene(destination, root=ROOT, contact_link='right_index_PP', workspace_limit=.08, number=406,
                thumb_contact_link='right_thumb_DP',solver_profile='baseline',
                grasp_object_part='base',enable_wrist_rotation=False):
    """Author new fixture parameters only; leave all archived USD untouched."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdLux, UsdUtils
    if not math.isfinite(workspace_limit) or not 0 < workspace_limit <= 1.2:
        raise ValueError('Authored Cartesian workspace must be within (0,1.2] meters')
    if solver_profile not in ('baseline','articulation_32_8','tgs_external_forces_each_iteration','pgs'):
        raise ValueError('Unknown prospective solver profile')
    if grasp_object_part not in ('base','top') or type(enable_wrist_rotation) is not bool:
        raise ValueError('Explicit grasp part and boolean wrist capability required')
    scope=scope_for(number);sample,family=SUPPORTED[number]
    folder, source = first_state(root,number)
    if source['source_sample']['number']!=number or source['source_sample']['sample_id']!=sample:
        raise ValueError('First state belongs to a different requested sample')
    assets = {'hand': folder/'converted_assets/right/right_sharpa_wave/right_sharpa_wave.usda',
              'object': folder/('converted_assets/object/'+family+'/'+family+'.usda')}
    stage = Usd.Stage.CreateNew(str(destination))
    world = UsdGeom.Xform.Define(stage, '/World'); stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    scene = UsdPhysics.Scene.Define(stage, '/World/Physics')
    scene.CreateGravityDirectionAttr((0., 0., -1.)); scene.CreateGravityMagnitudeAttr(9.81)
    # Author the real API declaration as well as its setting. This CPU path
    # can run without importing the GPU/PhysX Python extension; the API token
    # is the same USD schema authored by PhysxSceneAPI.Apply at SDK runtime.
    scene.GetPrim().AddAppliedSchema('PhysxSceneAPI')
    scene.GetPrim().CreateAttribute('physxScene:timeStepsPerSecond', Sdf.ValueTypeNames.Int).Set(240)
    if solver_profile=='tgs_external_forces_each_iteration':
        scene.GetPrim().CreateAttribute('physxScene:enableExternalForcesEveryIteration',Sdf.ValueTypeNames.Bool).Set(True)
    if solver_profile=='pgs':
        scene.GetPrim().CreateAttribute('physxScene:solverType',Sdf.ValueTypeNames.Token).Set('PGS')

    def body(path, position, mass=.1):
        x = UsdGeom.Xform.Define(stage, path)
        x.AddTranslateOp().Set(Gf.Vec3d(*position))
        UsdPhysics.RigidBodyAPI.Apply(x.GetPrim()).CreateKinematicEnabledAttr(False)
        UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(mass)
        x.GetPrim().CreateAttribute('physxRigidBody:disableGravity', Sdf.ValueTypeNames.Bool).Set(True)
        return x.GetPrim()

    # The three carriage coordinates are WORLD XYZ. The palm orientation remains
    # the released first-frame orientation; no source trajectory is replayed.
    center = source['hand_position']
    base = body('/World/Fixture/base', center)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    anchor = UsdPhysics.FixedJoint.Define(stage, '/World/Fixture/anchor')
    anchor.CreateBody1Rel().SetTargets([base.GetPath()]); anchor.CreateLocalPos0Attr(Gf.Vec3f(*center))
    last = base
    for name, axis in [('x', 'X'), ('y', 'Y'), ('z', 'Z')]:
        current = body('/World/Fixture/'+name, center)
        joint = UsdPhysics.PrismaticJoint.Define(stage, '/World/Fixture/drive_'+name)
        joint.CreateBody0Rel().SetTargets([last.GetPath()]); joint.CreateBody1Rel().SetTargets([current.GetPath()])
        joint.CreateAxisAttr(axis); joint.CreateLowerLimitAttr(-workspace_limit); joint.CreateUpperLimitAttr(workspace_limit)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'linear')
        drive.CreateTypeAttr('force'); drive.CreateStiffnessAttr(12000.); drive.CreateDampingAttr(180.)
        drive.CreateMaxForceAttr(35.); drive.CreateTargetPositionAttr(0.)
        last = current
    if enable_wrist_rotation:
        from arctic_motor_skills import add_wrist_stage
        last=add_wrist_stage(stage,last,center,body)
    hand = UsdGeom.Xform.Define(stage, '/World/Fixture/Hand')
    hand.GetPrim().GetReferences().AddReference(str(assets['hand']))
    cache = UsdGeom.XformCache()
    hand_links = {p.GetName(): str(p.GetPath()) for p in Usd.PrimRange(hand.GetPrim()) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    palm_path = hand_links['right_hand_C_MC']
    if contact_link not in hand_links:
        raise ValueError('Contact link must be an existing physical right-hand body')
    if thumb_contact_link not in hand_links or thumb_contact_link==contact_link:
        raise ValueError('Opposing diagnostic must bind a distinct existing physical right-hand body')
    if 'right_thumb_DP' not in hand_links:
        raise ValueError('Exact native thumb DP body is required for contact diagnostics')
    hq = source['hand_quaternion_wxyz']
    desired = Gf.Matrix4d().SetRotate(Gf.Quatd(float(hq[0]), Gf.Vec3d(*hq[1:])))
    desired.SetTranslateOnly(Gf.Vec3d(*center))
    local = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(palm_path))
    hand.MakeMatrixXform().Set(local.GetInverse()*desired)
    mount = UsdPhysics.FixedJoint.Define(stage, '/World/Fixture/palm_mount')
    mount.CreateBody0Rel().SetTargets([last.GetPath()]); mount.CreateBody1Rel().SetTargets([palm_path])
    mount.CreateLocalRot0Attr(Gf.Quatf(float(hq[0]), Gf.Vec3f(*hq[1:])))
    hand_joint_limits={}
    for p in Usd.PrimRange(hand.GetPrim()):
        if p.HasAPI(UsdPhysics.ArticulationRootAPI): p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if p.IsA(UsdPhysics.RevoluteJoint):
            joint=UsdPhysics.RevoluteJoint(p)
            hand_joint_limits[p.GetName()]=[math.radians(joint.GetLowerLimitAttr().Get()),math.radians(joint.GetUpperLimitAttr().Get())]
            target = float(source['hand_joints'].get(p.GetName(), 0.))
            drive = UsdPhysics.DriveAPI.Apply(p, 'angular')
            drive.CreateTypeAttr('force'); drive.CreateStiffnessAttr(8.); drive.CreateDampingAttr(.8)
            drive.CreateMaxForceAttr(1.5); drive.CreateTargetPositionAttr(math.degrees(target))
            p.AddAppliedSchema('PhysicsJointStateAPI:angular')
            p.CreateAttribute('state:angular:physics:position', Sdf.ValueTypeNames.Float).Set(math.degrees(target))
    if not all(math.isfinite(lo) and math.isfinite(hi) and lo<=0.<=hi for lo,hi in hand_joint_limits.values()):
        raise ValueError('Neutral preshape is outside original hand joint limits')
    base.AddAppliedSchema('PhysxArticulationAPI')
    base.CreateAttribute('physxArticulation:enabledSelfCollisions', Sdf.ValueTypeNames.Bool).Set(False)

    obj = UsdGeom.Xform.Define(stage, '/World/Object')
    obj.GetPrim().GetReferences().AddReference(str(assets['object']))
    q = Rotation.from_rotvec(source['object_axis_angle']).as_quat(scalar_first=True)
    obj.AddTranslateOp().Set(Gf.Vec3d(*source['object_position']))
    obj.AddOrientOp().Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*q[1:])))
    object_links = []
    for p in Usd.PrimRange(obj.GetPrim()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            object_links.append(str(p.GetPath()))
            UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(True)
            UsdPhysics.RigidBodyAPI(p).CreateKinematicEnabledAttr(False)
            p.CreateAttribute('physxRigidBody:disableGravity', Sdf.ValueTypeNames.Bool).Set(False)
            # Contact filters alone do not enable reporting in SDK 6. Author
            # the schema in the fresh fixture, then verify it via the real API
            # before physics starts. Archived source assets remain unchanged.
            p.AddAppliedSchema('PhysxContactReportAPI')
            p.CreateAttribute('physxContactReport:threshold', Sdf.ValueTypeNames.Float).Set(0.)
            # Sleeping bodies may stop producing solver contact reports even
            # while supported. Keep the passive object awake through a frozen
            # solver setting, never through forces, pose writes or wake-up calls.
            p.AddAppliedSchema('PhysxRigidBodyAPI')
            p.CreateAttribute('physxRigidBody:sleepThreshold', Sdf.ValueTypeNames.Float).Set(0.)
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            p.AddAppliedSchema('PhysxArticulationAPI')
            p.CreateAttribute('physxArticulation:sleepThreshold', Sdf.ValueTypeNames.Float).Set(0.)
        if p.IsA(UsdPhysics.RevoluteJoint):
            d = UsdPhysics.DriveAPI.Apply(p, 'angular')
            d.CreateStiffnessAttr(0.); d.CreateDampingAttr(0.); d.CreateMaxForceAttr(0.)
            p.AddAppliedSchema('PhysicsJointStateAPI:angular')
            p.CreateAttribute('state:angular:physics:position', Sdf.ValueTypeNames.Float).Set(math.degrees(source['object_joint_rad']))
    object_links.sort(key=lambda p: (p.count('/'), p))
    if len(object_links)!=2 or not object_links[0].endswith('/bottom') or not object_links[1].endswith('/top'):
        raise ValueError('Expected the exact native base/top articulated object bodies')
    grasp_object_body=object_links[0 if grasp_object_part=='base' else 1]
    cache = UsdGeom.XformCache()
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default','render','proxy']).ComputeWorldBound(obj.GetPrim()).ComputeAlignedRange()
    lo, hi = np.asarray(bbox.GetMin()), np.asarray(bbox.GetMax())
    table_top = float(lo[2]-.002)
    table = UsdGeom.Cube.Define(stage, '/World/Table'); table.CreateSizeAttr(1.)
    table.AddTranslateOp().Set(Gf.Vec3d(float((lo[0]+hi[0])/2), float((lo[1]+hi[1])/2), table_top-.02))
    table.AddScaleOp().Set(Gf.Vec3d(max(.7,float(hi[0]-lo[0]+.25)),max(.7,float(hi[1]-lo[1]+.25)),.04))
    table.CreateDisplayColorAttr([(0.2,.23,.27)]); UsdPhysics.CollisionAPI.Apply(table.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(table.GetPrim()).CreateKinematicEnabledAttr(True)
    table.GetPrim().CreateAttribute('physxRigidBody:disableGravity', Sdf.ValueTypeNames.Bool).Set(True)
    table_geometry=authored_static_table_geometry(stage,table_top)
    # Keep original collision shapes/geometry. No visual mesh is made collidable.
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.CollisionAPI): UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(True)
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            p.CreateAttribute('physxRigidBody:solverPositionIterationCount', Sdf.ValueTypeNames.Int).Set(32)
            p.CreateAttribute('physxRigidBody:solverVelocityIterationCount', Sdf.ValueTypeNames.Int).Set(8)
    articulation_roots=[p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if solver_profile=='articulation_32_8':
        for p in articulation_roots:
            p.AddAppliedSchema('PhysxArticulationAPI')
            p.CreateAttribute('physxArticulation:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(32)
            p.CreateAttribute('physxArticulation:solverVelocityIterationCount',Sdf.ValueTypeNames.Int).Set(8)
    UsdLux.DomeLight.Define(stage, '/World/Light').CreateIntensityAttr(1500.)
    # Freeze collider vertices in their actual rigid-body frames for plane clearance.
    local_points=owned_collision_vertices(stage,obj.GetPrim(),object_links)
    if not all(local_points.values()): raise ValueError('Every object body must have collision vertices')
    hand_points={path:vertices for path,vertices in
                 owned_collision_vertices(stage,hand.GetPrim(),hand_links.values()).items() if vertices}
    stage.GetRootLayer().Save()
    layers,external_assets,unresolved=UsdUtils.ComputeAllDependencies(str(destination))
    if unresolved:raise ValueError('Prepared actor dependencies do not all resolve')
    dependencies={}
    for path in [Path(layer.realPath) for layer in layers if layer.realPath]+[Path(p) for p in external_assets]:
        path=path.resolve()
        if path==Path(destination).resolve():continue
        path.relative_to(root.resolve())
        if not path.is_file() or path.is_symlink():raise ValueError('Actor dependency must be a regular local file')
        dependencies[str(path)]={'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)}
    config_path = root/grab_registry.config_relative(number)
    if json.loads(config_path.read_text()).get('sample')!={'dataset':'arctic','sample_id':sample}:
        raise ValueError('Unchanged checker config belongs to a different sample')
    from arctic_grasp_quality import QUALITY_CONTRACT
    from arctic_motor_skills import motor_capabilities
    return {'scope': scope, 'number': number, 'object_family':family, 'source': source,
            'grasp_object_part':grasp_object_part,'grasp_object_body':grasp_object_body,
            'motor_capabilities':motor_capabilities(hand_joint_limits,wrist_enabled=True) if enable_wrist_rotation else None,
            'physical_quality_contract':json.loads(json.dumps(QUALITY_CONTRACT)),
            'solver_configuration':{'profile':solver_profile,
                'articulation_roots':[str(p.GetPath()) for p in articulation_roots],
                'articulation_iteration_override':{'position':32,'velocity':8} if solver_profile=='articulation_32_8' else None,
                'rigid_body_iterations':{'position':32,'velocity':8},
                'scene_solver_override':'PGS' if solver_profile=='pgs' else None,
                'external_forces_every_iteration_override':True if solver_profile=='tgs_external_forces_each_iteration' else None},
            'hand_links':hand_links, 'palm_body':palm_path, 'contact_body':hand_links[contact_link],
            'thumb_contact_body':hand_links[thumb_contact_link],'hand_joint_limits_rad':hand_joint_limits,
            'workspace_limit_m':workspace_limit,
            'object_bodies':object_links, 'support_body':'/World/Table', 'table_top_m':table_top,
            'authored_table_geometry':table_geometry,
            'object_collider_points_body':local_points, 'config':str(config_path), 'config_sha256':sha(config_path),
            'hand_collider_points_body':hand_points,
            'assets':{k:{'path':str(v),'sha256':sha(v)} for k,v in assets.items()},
            'asset_dependencies':[dependencies[p] for p in sorted(dependencies)],
            'contact_measurement_configuration':{'object_rigid_body_sleep_threshold':0.,
                'object_articulation_sleep_threshold':0.,
                'reason':'retain actual solver contact reports at rest; no injected force or per-step wake-up'},
            'self_collision':'disabled_within_hand_fixture_only',
            'object_control':'passive_dynamic_gravity_contact_no_drive',
            'initialization':'released_first_frame_hand_and_object; Cartesian mount and table are authored',
            'limitations':['one prospectively fixed contact-link/object-part pair is scored; hand-contact aggregation is forbidden',
                           'source-scene/body/persona fidelity and whole-body safety are not validated']}


def contact_slip(points, normals, object_com, object_velocity, hand_com, hand_velocity):
    """Contact-point slip from SDK velocities defined at each world COM."""
    import numpy as np
    if not len(points): return 0.  # empty contact set; independently measured zero force fails acquisition
    relative=(object_velocity[:3]+np.cross(object_velocity[3:],points-object_com)-hand_velocity[:3]-np.cross(hand_velocity[3:],points-hand_com))
    tangent=relative-(relative*normals).sum(axis=1)[:,None]*normals
    return float(np.linalg.norm(tangent,axis=1).max())


def bounded_hand_target(command, names, limits, positions):
    """Change only named finger motors, within original asset joint limits."""
    import numpy as np
    target=np.asarray(command).copy()
    if set(positions)!=set(limits):raise ValueError('Hand target must bind every original finger joint')
    for name,value in positions.items():
        lower,upper=limits[name]
        if name not in names or not math.isfinite(value) or not lower<=value<=upper:
            raise ValueError('Hand motor target outside original joint limits: '+name)
        target[names.index(name)]=value
    return target


def reviewed_close_motor_target(command,names,spec,fraction):
    """Use the same documented numerical-zero rule as the callback interface."""
    from arctic_motor_skills import reviewed_close_positions,MOTOR_ZERO_EPS_RAD
    positions,corrections=reviewed_close_positions(spec['source']['hand_joints'],spec['hand_joint_limits_rad'],fraction)
    target=bounded_hand_target(command,names,spec['hand_joint_limits_rad'],positions)
    return target,{'absolute_zero_epsilon_rad':MOTOR_ZERO_EPS_RAD,'corrections':corrections,
                   'scope':'Controller target roundoff only; original source arrays and native joint limits unchanged.'}


def measured_contact_patch(data, matrix, column, object_com, object_velocity, hand_com, hand_velocity,
                           *, row, object_body, hand_body):
    """Read one actual PhysX object/hand pair, including its contact-point slip."""
    import numpy as np
    forces,points,normals,separations,counts,starts=data
    if (np.ndim(matrix)!=3 or matrix.shape[2]!=3 or counts.shape!=matrix.shape[:2]
            or starts.shape!=counts.shape or type(row) is not int or type(column) is not int
            or not 0<=row<matrix.shape[0] or not 0<=column<matrix.shape[1]):
        raise RuntimeError('Actual PhysX object row/filter column is missing or inconsistent')
    if (not isinstance(object_body,str) or not object_body.startswith('/')
            or not isinstance(hand_body,str) or not hand_body.startswith('/') or object_body==hand_body):
        raise RuntimeError('Explicit actual object/hand body identities are required')
    if (any(np.asarray(c).shape!=(3,) for c in [object_com,hand_com])
            or any(np.asarray(v).shape!=(6,) for v in [object_velocity,hand_velocity])
            or not np.isfinite(np.r_[object_com,hand_com,object_velocity,hand_velocity]).all()):
        raise RuntimeError('Invalid measured body-specific COM or velocity')
    if (points.ndim!=2 or points.shape[1]!=3 or normals.shape!=points.shape
            or len(forces)!=len(points) or len(separations)!=len(points)):
        raise RuntimeError('Actual PhysX contact buffers have inconsistent shapes')
    count,start=int(counts[row,column]),int(starts[row,column])
    if count<0 or (count and (start<0 or start+count>len(points))):raise RuntimeError('Invalid PhysX contact slice')
    ids=slice(start,start+count) if count else slice(0,0)
    patch=points[ids];normal=normals[ids]
    vector=np.asarray(matrix[row,column])
    force=float(np.abs(forces[ids]).sum())
    slip=contact_slip(patch,normal,object_com,object_velocity,hand_com,hand_velocity)
    if not np.isfinite(np.r_[vector,force,slip,patch.ravel(),normal.ravel()]).all():
        raise RuntimeError('Nonfinite actual contact patch measurement')
    return {'normal_force_N':force,'force_vector_N':vector.tolist(),'slip_speed_m_s':slip,
            'count':count,'points':patch.tolist(),'normals':normal.tolist(),
            'separations_m':separations[ids].reshape(-1).tolist(),
            'body_pair':[object_body,hand_body],'object_row':row,'hand_filter_column':column,
            'force_vector_reference':'force_on_object_in_world_axes'}


def measured_object_hand_patches(data,matrix,object_bodies,hand_filter_indices,body_paths,com_world,velocities):
    """Read every explicit object-part/hand pair using its own measured state."""
    import numpy as np
    if (matrix.shape[0]!=len(object_bodies) or len(set(object_bodies))!=len(object_bodies)
            or len(set(body_paths))!=len(body_paths) or np.asarray(com_world).shape!=(len(body_paths),3)
            or np.asarray(velocities).shape!=(len(body_paths),6)):
        raise RuntimeError('Actual object-row/body-state coverage is incomplete')
    result={}
    for row,object_body in enumerate(object_bodies):
        if object_body not in body_paths:raise RuntimeError('Object part lacks measured rigid-body state')
        obj=body_paths.index(object_body);pairs={}
        for hand_body,column in hand_filter_indices.items():
            if hand_body not in body_paths:raise RuntimeError('Hand filter lacks measured rigid-body state')
            hand=body_paths.index(hand_body)
            pairs[hand_body]=measured_contact_patch(data,matrix,column,com_world[obj],velocities[obj],
                      com_world[hand],velocities[hand],row=row,object_body=object_body,hand_body=hand_body)
        result[object_body]=pairs
    return result


def world_centers_of_mass(positions, quaternions_wxyz, local_com_positions):
    """Transform actual SDK local COM readback into the world frame."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    p,q,c=map(np.asarray,(positions,quaternions_wxyz,local_com_positions))
    if (p.ndim!=2 or p.shape[1]!=3 or c.shape!=p.shape or q.shape!=(len(p),4)
            or not all(np.isfinite(a).all() for a in (p,q,c))
            or np.max(np.abs(np.linalg.norm(q,axis=1)-1.))>.001):
        raise ValueError('Invalid measured actor/COM poses')
    return Rotation.from_quat(q,scalar_first=True).apply(c)+p


def completion_window(trace, hold_s=.5):
    """Fixed tail long enough for the hold; no passing-window search or retiming.

    A callback DT can be float32. Reserve one extra sampled interval so the
    measured boundary cannot be dropped by a floating-point cutoff comparison.
    """
    count=math.ceil(hold_s/(4*DT))+2
    if len(trace)<count:raise ValueError('Not enough actual completion observations')
    final=trace[-count:]
    if final[-1]['t']-final[0]['t']<hold_s:
        raise ValueError('Actual completion window is shorter than the unchanged hold criterion')
    return final


def fixed_grasp_binding(spec):
    """Bind one declared grasp part; support covers every native object part."""
    part=spec['grasp_object_part'];body=spec['grasp_object_body'];bodies=spec['object_bodies']
    if len(bodies)!=2 or part not in ('base','top') or body!=bodies[0 if part=='base' else 1]:
        raise ValueError('Fixed grasp part/body mismatch')
    return {'entity_id':'selected_finger_'+spec['object_family']+'_'+part,
            'hand_body':spec['contact_body'],'object_body':body,'support_body':spec['support_body'],
            'support_object_bodies':list(bodies)}


def export_telemetry_frame(frame,binding):
    """Export raw fixed-pair sensors and separately identified part support."""
    from arctic_grasp_measurements import aggregate_support_measurement
    entity=binding['entity_id'];pair=[binding['hand_body'],binding['object_body']]
    patch=frame['selected_contact_patch']
    if (patch['body_pair']!=[pair[1],pair[0]]
            or patch['normal_force_N']!=frame['hand_contact_force_N']
            or patch['slip_speed_m_s']!=frame['contact_slip_speed_m_s']):
        raise ValueError('Exported grasp signals differ from the fixed raw object/hand contact patch')
    def signal(value,unit,origin,entity_id,body_pair=None,valid=True):
        result={'value':value,'unit':unit,'origin':origin,'entity_id':entity_id,
                'source':'simulator_state','valid':valid}
        if body_pair is not None:result['body_pair']=body_pair
        return result
    measurements={
        'hand_contact_force':signal(frame['hand_contact_force_N'],'N','contact_report',entity,pair,frame['contact_measurements_valid']),
        'contact_slip_speed':signal(frame['contact_slip_speed_m_s'],'m/s','contact_kinematics',entity,pair,frame['contact_measurements_valid']),
        'object_control_source':signal('contact_dynamics','1','control_audit',pair[1])}
    for key,field,unit,origin in [('support_contact_force','contact_force_N','N','contact_report'),
                                  ('support_clearance','clearance_m','m','part_support_geometry')]:
        components=[]
        for body in binding['support_object_bodies']:
            part=frame['support_object_part_measurements'][body]
            if part['body_pair']!=[body,binding['support_body']]:
                raise ValueError('Support component body identity differs from the measured native part')
            components.append(signal(part[field],unit,origin,body,[body,binding['support_body']],part['valid']))
        measurements[key]=aggregate_support_measurement(binding,key,components)
    for field,body in [('hand_pose_world',pair[0]),('object_pose_world',pair[1])]:
        actual=frame['bodies'][body]
        measurements[field]=signal({k:actual[k] for k in ['position_m','quaternion_wxyz']},
                                   'pose','rigid_body_readback',body)
    return {'t':frame['t'],'measurements':measurements}


def velocity_matrix(value):
    """Bind SDK 6's (linear, angular) Warp tensors to explicit [v, omega]."""
    import numpy as np
    array = lambda x: np.asarray(x.numpy() if hasattr(x, 'numpy') else x)
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError('Expected measured linear and angular velocity tensors')
        linear, angular = map(array, value)
        if linear.ndim != 2 or linear.shape[1] != 3 or angular.shape != linear.shape:
            raise ValueError('Velocity tensors must have matching (N,3) shapes')
        result = np.concatenate((linear, angular), axis=1)
    else:
        result = array(value)
        if result.ndim != 2 or result.shape[1] != 6:
            raise ValueError('Measured velocity matrix must have shape (N,6)')
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite measured rigid-body velocity')
    return result


def initialize_passive_object_joint(articulation, angle, out):
    """One explicit source-state reset before settling; no object motor target."""
    import numpy as np
    if list(articulation.dof_names)!=['rotation'] or not math.isfinite(angle):
        raise RuntimeError('Expected exactly the native passive object rotation DOF')
    def measured():
        value=articulation.get_dof_positions()
        value=np.asarray(value.numpy() if hasattr(value,'numpy') else value)
        if value.shape!=(1,1) or not np.isfinite(value).all():
            raise RuntimeError('Invalid measured passive-object joint position')
        return float(value[0,0])
    audit={'phase':'initialization_only_before_initial_settle','expected_source_angle_rad':angle,
           'before_reset_angle_rad':measured(),'operations':[],
           'object_root_pose_writes':0,'object_force_writes':0,'object_motor_targets':0,
           'post_reset_object_actuation':'none_passive_zero_drive','status':'INITIALIZING'}
    write(out/'object_initialization.json',audit)
    articulation.set_dof_positions(np.array([[angle]],dtype=np.float32))
    audit['operations'].append('set_object_dof_position_once_to_exact_source_first_frame')
    articulation.set_dof_velocities(np.zeros((1,1),dtype=np.float32))
    audit['operations'].append('set_object_dof_velocity_once_to_zero_at_reset')
    audit['actual_reset_angle_rad']=measured()
    audit['status']='PASS' if abs(audit['actual_reset_angle_rad']-angle)<=1e-5 else 'FAIL'
    write(out/'object_initialization.json',audit)
    if audit['status']!='PASS':raise RuntimeError('Nonzero source object joint reset was not honored by the SDK')
    return audit


class PhysicsStepClock:
    """Integrate observed PhysX step events, independently of the SDK counter.

    The raw SimulationManager clock remains in every trace row. No multiplier
    is applied to it. Only actual callback DT is integrated, after requiring
    exactly one valid physics callback for each commanded simulator step.
    """
    def __init__(self, expected_dt=DT):
        if not math.isfinite(expected_dt) or expected_dt <= 0:
            raise ValueError('Physics callback DT must be finite and positive')
        self.expected_dt=expected_dt;self.time=0.;self.events=0;self.issues=[]

    def on_step(self, dt):
        self.events+=1
        if not isinstance(dt,(int,float)) or not math.isfinite(dt) or abs(dt-self.expected_dt)>1e-7:
            self.issues.append('Unexpected PhysX callback DT: '+str(dt))
            return
        self.time+=float(dt)

    def before_command(self):
        return self.events,self.time

    def verify_command(self, before):
        count=self.events-before[0];elapsed=self.time-before[1]
        if self.issues or count!=1 or abs(elapsed-self.expected_dt)>1e-7:
            raise RuntimeError('Physics step event count/DT mismatch: '+str({'events':count,'elapsed':elapsed,'issues':self.issues}))
        return elapsed


def load_prepared_scene(directory, destination, root=ROOT, *, contact_link, workspace_limit, number=406,
                        thumb_contact_link='right_thumb_DP',solver_profile='baseline',
                        grasp_object_part='base',enable_wrist_rotation=False):
    """Verify CPU-authored fixture bytes and copy them before starting the SDK."""
    directory=Path(directory).resolve();destination=Path(destination)
    spec=json.loads((directory/'scene.json').read_text())
    receipt=json.loads((directory/'verification.json').read_text())
    scene=directory/'initial.usda'
    if receipt.get('status')!='BUILT_ONLY_NOT_EXECUTED' or receipt.get('producer_sha256')!=sha(__file__):
        raise ValueError('Prepared fixture must be built by this exact driver revision')
    if receipt.get('scene_sha256')!=sha(scene) or receipt.get('scene_spec_sha256')!=sha(directory/'scene.json'):
        raise ValueError('Prepared fixture scene/spec bytes changed')
    if (spec.get('scope')!=scope_for(number) or spec.get('number')!=number
            or spec.get('object_family')!=SUPPORTED[number][1] or spec.get('workspace_limit_m')!=workspace_limit):
        raise ValueError('Prepared fixture identity/workspace mismatch')
    if spec.get('solver_configuration',{}).get('profile')!=solver_profile:
        raise ValueError('Prepared prospective solver profile mismatch')
    from arctic_grasp_quality import QUALITY_CONTRACT
    from arctic_motor_skills import motor_capabilities
    if spec.get('physical_quality_contract')!=QUALITY_CONTRACT:
        raise ValueError('Prepared prospective physical quality contract mismatch')
    bodies=spec.get('object_bodies',[])
    if (len(bodies)!=2 or grasp_object_part not in ('base','top')
            or spec.get('grasp_object_part')!=grasp_object_part
            or spec.get('grasp_object_body')!=bodies[0 if grasp_object_part=='base' else 1]):
        raise ValueError('Prepared fixed grasp object part mismatch')
    expected_caps=motor_capabilities(spec['hand_joint_limits_rad'],wrist_enabled=True) if enable_wrist_rotation else None
    if spec.get('motor_capabilities')!=expected_caps:
        raise ValueError('Prepared motor capability mismatch')
    if spec.get('contact_body')!=spec.get('hand_links',{}).get(contact_link):
        raise ValueError('Prepared contact-body binding mismatch')
    if (spec.get('thumb_contact_body')!=spec.get('hand_links',{}).get(thumb_contact_link)
            or spec.get('thumb_contact_body')==spec.get('contact_body')):
        raise ValueError('Prepared opposing diagnostic body binding mismatch')
    source=spec['source'];source_path=root/source['source_file']
    if source['source_sample']['sample_id']!=SUPPORTED[number][0]:
        raise ValueError('Prepared native sample binding mismatch')
    if sha(source_path)!=source['source_sha256'] or sha(spec['config'])!=spec['config_sha256']:
        raise ValueError('Prepared source or unchanged checker config changed')
    if 'native_binding' in source:
        binding=source['native_binding']
        if sha(root/binding['native_receipt_file'])!=binding['native_receipt_sha256']:
            raise ValueError('Prepared native receipt changed')
        if any(sha(root/r['path'])!=r['sha256'] for r in binding['identity_files']):
            raise ValueError('Prepared native identity manifest changed')
    for asset in spec['assets'].values():
        if sha(asset['path'])!=asset['sha256']:
            raise ValueError('Prepared actor asset changed')
    if not spec.get('asset_dependencies'):raise ValueError('Prepared transitive actor dependencies are unbound')
    for dependency in spec['asset_dependencies']:
        path=Path(dependency['path'])
        if path.stat().st_size!=dependency['bytes'] or sha(path)!=dependency['sha256']:
            raise ValueError('Prepared transitive actor dependency changed')
    shutil.copy2(scene,destination/'initial.usda')
    shutil.copy2(directory/'scene.json',destination/'scene.json')
    write(destination/'prepared_fixture.json',{'directory':str(directory),'scene_sha256':sha(scene),
                                            'scene_spec_sha256':sha(directory/'scene.json'),
                                            'authored_before_sdk_startup':True})
    return spec


def register_existing_physics_scene(manager, stage, path='/World/Physics'):
    """Use the SDK's public registration route, never its private scene map."""
    manager.set_default_physics_scene(path)
    registered=manager.get_physics_scenes()
    expected_root=stage.GetRootLayer().identifier
    if len(registered)!=1:
        raise RuntimeError('Public scene registration did not produce exactly one registered scene')
    prim=registered[0].prim
    if str(prim.GetPath())!=path or prim.GetStage().GetRootLayer().identifier!=expected_root:
        raise RuntimeError('Public scene registration points to a different scene or stage')


def close_sdk_cleanly(app, out, timeline=None, *, shutdown='full', exit_code=1):
    """Stop physics, then use the explicitly recorded SDK worker exit mode.

    SDK fast exit is a standalone-worker workaround for the installed SDK's
    post-full-cleanup native crash, not a repair of full extension cleanup.
    All result files must already be closed; an outer supervisor owns broker
    drain and the shared lock. The SDK receives the real worker error status.
    """
    if shutdown not in ('full','fast') or type(exit_code) is not int or exit_code<0:
        raise ValueError('Explicit SDK shutdown mode and nonnegative worker exit code required')
    if timeline is None:
        import omni.timeline
        timeline=omni.timeline.get_timeline_interface()
    audit={'status':'stopping_timeline','skip_cleanup':False,'fast_shutdown':shutdown=='fast',
           'worker_exit_code_requested':exit_code,
           'full_cleanup_fixed':False}
    write(Path(out)/'cleanup.json',audit)
    timeline.stop()
    app.update();app.update()  # deliver stop/invalidation callbacks, no physics step
    audit.update(status='timeline_stop_delivered',timeline_stopped=not timeline.is_playing())
    write(Path(out)/'cleanup.json',audit)
    if not audit['timeline_stopped']:
        raise RuntimeError('Timeline did not stop before SDK shutdown')
    if shutdown=='fast':
        audit['status']='official_sdk_fast_worker_exit_requested'
        write(Path(out)/'cleanup.json',audit)
        app.close(wait_for_replicator=False,skip_cleanup=False,exit_code=exit_code)
        raise RuntimeError('SDK fast worker exit unexpectedly returned')
    audit['status']='calling_full_sdk_close';write(Path(out)/'cleanup.json',audit)
    app.close(wait_for_replicator=False,skip_cleanup=False)
    audit['status']='sdk_close_returned';write(Path(out)/'cleanup.json',audit)


def finish_sdk_worker(app, out, *, shutdown, exit_code, timeline=None):
    """Do not let a Python cleanup error reach the SDK destructor's exit 0.

    The installed fast SDK exits natively and does not return through Python
    on its normal path. Any Python exception here is a worker lifecycle error.
    """
    try:
        close_sdk_cleanly(app,out,timeline,shutdown=shutdown,exit_code=exit_code)
    except BaseException as exc:
        try:
            write(Path(out)/'cleanup_error.json',{'status':'ERROR','error':repr(exc),
                  'worker_exit_code_requested':1,'physical_result_unchanged':True})
        except Exception:
            pass  # A full disk must not prevent the SDK receiving failure status.
        app.close(wait_for_replicator=False,skip_cleanup=False,exit_code=1)
        raise


def simulate(args, app, spec):
    import numpy as np
    from scipy.spatial.transform import Rotation
    import omni.usd, omni.physx, omni.timeline
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from arctic_grasp_measurements import evaluate
    from arctic_trace_io import TraceTail,open_trace
    from pxr import PhysxSchema, UsdPhysics, PhysicsSchemaTools, Sdf
    SimulationManager.enable_usd_notice_handler(True)
    omni.usd.get_context().open_stage(str(args.out/'initial.usda'))
    for _ in range(8): app.update()
    robot=Articulation('/World/Fixture/base',reset_xform_op_properties=False)
    passive_object=Articulation(spec['object_bodies'][0],reset_xform_op_properties=False)
    paths=list(spec['hand_links'].values())+spec['object_bodies']
    bodies=RigidPrim(paths,reset_xform_op_properties=False)
    # The first four filters keep the existing scoring/diagnostic indices.
    # Remaining exact hand bodies are diagnostics only, never force substitutes.
    filters,hand_filter_indices=hand_contact_filters(spec['hand_links'].values(),
                  spec['contact_body'],spec['support_body'],spec['palm_body'],spec['thumb_contact_body'])
    contacts=RigidPrim(spec['object_bodies'],reset_xform_op_properties=False,contact_filter_paths=filters,max_contact_count=8192)
    write(args.out/'contact_filter_bindings.json',{'object_rows':spec['object_bodies'],
          'filter_columns':filters,'explicit_hand_body_columns':hand_filter_indices,
          'measurement_coverage':'every explicit object body x every native hand body; no missing-row substitution',
          'scored_body':spec['contact_body'],'other_hand_patches':'diagnostic_only_no_aggregate_success'})
    contacts.set_enabled_contact_tracking([True], threshold=0.)
    active_stage = omni.usd.get_context().get_stage()
    if args.contact_ablation:
        # Negative control only: same prepared fixture and motor plan, with every hand/object contact pair filtered.
        for path in spec['object_bodies']:
            UsdPhysics.FilteredPairsAPI.Apply(active_stage.GetPrimAtPath(path)).CreateFilteredPairsRel().SetTargets(list(spec['hand_links'].values()))
    sensor_preflight = []
    for path in spec['object_bodies']:
        prim = active_stage.GetPrimAtPath(path)
        applied = prim.HasAPI(PhysxSchema.PhysxContactReportAPI)
        threshold = PhysxSchema.PhysxContactReportAPI(prim).GetThresholdAttr().Get() if applied else None
        rigid_sleep=PhysxSchema.PhysxRigidBodyAPI(prim).GetSleepThresholdAttr().Get()
        articulation_sleep=(PhysxSchema.PhysxArticulationAPI(prim).GetSleepThresholdAttr().Get()
                            if prim.HasAPI(UsdPhysics.ArticulationRootAPI) else None)
        sensor_preflight.append({'body': path, 'contact_report_api': applied, 'threshold_N': threshold,
                                 'rigid_body_sleep_threshold':rigid_sleep,
                                 'articulation_sleep_threshold':articulation_sleep})
    write(args.out/'sensor_preflight.json', {'status': 'PASS' if all(r['contact_report_api'] and r['threshold_N']==0.
                                           and r['rigid_body_sleep_threshold']==0.
                                           and r['articulation_sleep_threshold'] in (None,0.) for r in sensor_preflight) else 'FAIL',
                                           'bodies': sensor_preflight, 'before_setup_simulation': True})
    if not all(r['contact_report_api'] and r['threshold_N']==0. for r in sensor_preflight):
        raise RuntimeError('PhysX contact reporting is not enabled on every measured object body')
    if not all(r['rigid_body_sleep_threshold']==0. and r['articulation_sleep_threshold'] in (None,0.) for r in sensor_preflight):
        raise RuntimeError('Prepared passive-object no-sleep contact measurement configuration changed')
    def scene_state():
        registered=SimulationManager.get_physics_scenes()
        return {'usd_scenes':[str(p.GetPath()) for p in active_stage.Traverse() if p.IsA(UsdPhysics.Scene)],
                'registered_scenes':[{'path':str(s.prim.GetPath()),'root_layer':s.prim.GetStage().GetRootLayer().identifier,'dt':s.get_dt()} for s in registered],
                # get_physics_dt itself creates a default scene when the map
                # is empty, so it must not be called until registration exists.
                'manager_dt':SimulationManager.get_physics_dt() if registered else None,
                'sdk_clock':SimulationManager.get_simulation_time(),
                'sdk_steps':SimulationManager.get_num_physics_steps(),
                'active_root_layer':active_stage.GetRootLayer().identifier}
    preflight={'before_registration':scene_state()}
    write(args.out/'physics_scene_preflight.json',preflight)
    if preflight['before_registration']['usd_scenes']!=['/World/Physics']:
        raise RuntimeError('Prepared fixture must contain exactly the intended physics scene')
    if not active_stage.GetPrimAtPath('/World/Physics').HasAPI(PhysxSchema.PhysxSceneAPI):
        raise RuntimeError('Prepared physics scene lacks PhysxSceneAPI')
    scene_api=PhysxSchema.PhysxSceneAPI(active_stage.GetPrimAtPath('/World/Physics'))
    external_forces=scene_api.GetEnableExternalForcesEveryIterationAttr()
    preflight['solver_condition_before_setup']={
        'solver_type':scene_api.GetSolverTypeAttr().Get(),
        'solver_type_authored':scene_api.GetSolverTypeAttr().HasAuthoredValueOpinion(),
        'external_forces_every_iteration':external_forces.Get(),
        'external_forces_every_iteration_authored':external_forces.HasAuthoredValueOpinion()}
    write(args.out/'physics_scene_preflight.json',preflight)
    expected_external=spec.get('solver_configuration',{}).get('external_forces_every_iteration_override')
    if expected_external is not None and (
            external_forces.Get() is not expected_external or not external_forces.HasAuthoredValueOpinion()
            or scene_api.GetSolverTypeAttr().Get()!='TGS'):
        raise RuntimeError('Prospective TGS external-force setting is not active before simulation setup')
    expected_solver=spec.get('solver_configuration',{}).get('scene_solver_override')
    if expected_solver is not None and (
            scene_api.GetSolverTypeAttr().Get()!=expected_solver or not scene_api.GetSolverTypeAttr().HasAuthoredValueOpinion()
            or external_forces.Get() is not False or external_forces.HasAuthoredValueOpinion()):
        raise RuntimeError('Prospective isolated PGS setting is not active before simulation setup')
    try:
        register_existing_physics_scene(SimulationManager,active_stage)
    finally:
        preflight['after_registration']=scene_state()
        write(args.out/'physics_scene_preflight.json',preflight)
    SimulationManager.setup_simulation(dt=DT,device='cpu')
    engine=SimulationManager.get_active_physics_engine()
    if engine!='physx':raise RuntimeError('This contact probe requires the actual PhysX backend, got '+str(engine))
    preflight['after_setup']=scene_state()
    write(args.out/'physics_scene_preflight.json',preflight)
    configured=preflight['after_setup'];registered=configured['registered_scenes']
    if (configured['usd_scenes']!=['/World/Physics'] or len(registered)!=1
            or registered[0]['path']!='/World/Physics' or registered[0]['root_layer']!=configured['active_root_layer']
            or abs(configured['manager_dt']-DT)>1e-7):
        raise RuntimeError('Setup changed the single scene or requested physics DT')
    omni.timeline.get_timeline_interface().play();app.update()
    after_play=scene_state()
    preflight['after_play']=after_play
    write(args.out/'physics_scene_preflight.json',preflight)
    if after_play['usd_scenes']!=['/World/Physics'] or len(after_play['registered_scenes'])!=1:
        raise RuntimeError('Expected exactly one active and registered physics scene')
    if (after_play['registered_scenes'][0]['path']!='/World/Physics'
            or after_play['registered_scenes'][0]['root_layer']!=after_play['active_root_layer'] or abs(after_play['manager_dt']-DT)>1e-7):
        raise RuntimeError('Stale scene registry or physics-DT mismatch')
    names=list(robot.dof_names)
    from arctic_motor_skills import WRIST_JOINT_NAMES
    wrist_enabled=bool(spec.get('motor_capabilities') and spec['motor_capabilities']['wrist_enabled'])
    if any((name in names)!=wrist_enabled for name in WRIST_JOINT_NAMES):
        raise RuntimeError('Actual wrist DOFs differ from the frozen motor capabilities')
    command=np.array([float(spec['source']['hand_joints'].get(n,0.)) for n in names],dtype=np.float32)
    robot.set_dof_positions(command[None]); robot.set_dof_velocities(np.zeros_like(command)[None])
    robot.set_dof_position_targets(command[None])
    initialization=initialize_passive_object_joint(passive_object,float(spec['source']['object_joint_rad']),args.out)
    # Reset initialization ends here. Only robot joint motor targets follow.
    step_clock=PhysicsStepClock()
    subscription=omni.physx.get_physx_interface().subscribe_physics_step_events(step_clock.on_step)
    physics_interface=omni.physx.get_physx_simulation_interface()
    stage_id=omni.usd.get_context().get_stage_id()
    body_ids={path:PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path)) for path in spec['object_bodies']}
    clock=0.;tick=0;trace=TraceTail(capacity=512);phase='initial_settle'
    velocity_reader=None;velocity_series=None;velocity_summary=None
    raw_path=args.out/'trace.jsonl.gz';trace_context=ExitStack()
    stream=trace_context.enter_context(open_trace(raw_path,'xt'))
    def sample(record=True):
        p,q=[x.numpy() for x in bodies.get_world_poses()];vel=velocity_matrix(bodies.get_velocities())
        com_local=bodies.get_coms()[0].numpy()
        com_world=world_centers_of_mass(p,q,com_local)
        data=[x.numpy() for x in contacts.get_contact_force_data(dt=DT)]
        force,points,normals,separations,counts,starts=data
        if int(counts.sum())>0 and int(counts.sum())>=len(force):
            raise RuntimeError('PhysX contact buffer may be saturated; do not score truncated contact measurements')
        support_matrix=contacts.get_contact_force_matrix(dt=DT).numpy()
        part_hand_patches=measured_object_hand_patches(data,support_matrix,spec['object_bodies'],
                                                     hand_filter_indices,paths,com_world,vel)
        all_hand_patches=part_hand_patches[spec['object_bodies'][0]]
        scored_patches=part_hand_patches[spec['grasp_object_body']]
        selected=scored_patches[spec['contact_body']];thumb=scored_patches[spec['thumb_contact_body']]
        contact_force=selected['normal_force_N'];slip=selected['slip_speed_m_s']
        vectors=np.array([selected['force_vector_N'],thumb['force_vector_N']]);magnitudes=np.linalg.norm(vectors,axis=1)
        cosine=float(np.dot(*vectors)/np.prod(magnitudes)) if np.all(magnitudes>0.) else None
        support_parts={}
        sleep_states={path:bool(physics_interface.is_sleeping(stage_id,body)) for path,body in body_ids.items()}
        for body,vertices in spec['object_collider_points_body'].items():
            j=paths.index(body);world_points=Rotation.from_quat(q[j],scalar_first=True).apply(vertices)+p[j]
            row=spec['object_bodies'].index(body)
            support_parts[body]={'contact_force_N':float(np.linalg.norm(support_matrix[row,1])),
                'clearance_m':float(world_points[:,2].min())-spec['table_top_m'],
                'body_pair':[body,spec['support_body']],'valid':not sleep_states[body]}
        support=math.fsum(part['contact_force_N'] for part in support_parts.values())
        clearance=min(part['clearance_m'] for part in support_parts.values())
        if not np.isfinite(np.r_[p.ravel(),q.ravel(),vel.ravel(),contact_force,support,slip,clearance,
                [part[key] for part in support_parts.values() for key in ('contact_force_N','clearance_m')]]).all():
            raise RuntimeError('Nonfinite simulator measurement')
        f={'t':clock,'clock_source':'sum_of_verified_PhysX_step_callback_dt',
           'sdk_clock_raw':SimulationManager.get_simulation_time(),'sdk_steps_raw':SimulationManager.get_num_physics_steps(),
           'observed_physics_step_callbacks':step_clock.events,
           'phase':phase,'joint_positions':robot.get_dof_positions().numpy()[0].tolist(),
           'passive_object_joint_positions_rad':passive_object.get_dof_positions().numpy()[0].tolist(),
           'bodies':{path:{'position_m':x.tolist(),'quaternion_wxyz':y.tolist(),'velocity':z.tolist(),
                           'center_of_mass_local_m':c.tolist(),'center_of_mass_world_m':cw.tolist(),
                           'velocity_reference':'world_linear_velocity_at_COM_and_world_angular_velocity'}
                     for path,x,y,z,c,cw in zip(paths,p,q,vel,com_local,com_world)},
           'hand_contact_force_N':contact_force,'support_contact_force_N':support,'support_clearance_m':clearance,
           'support_object_part_measurements':support_parts,
           'contact_slip_speed_m_s':slip,'contact_points':selected['points'],'contact_normals':selected['normals'],
           'contact_separations_m':selected['separations_m'],'pair_contacts_count':counts.tolist(),
           'selected_contact_patch':selected,'thumb_contact_patch':thumb,
           'explicit_hand_body_base_contact_patches':all_hand_patches,
           'explicit_hand_body_other_part_contact_patches':{body:pairs for body,pairs in part_hand_patches.items()
                                                          if body!=spec['object_bodies'][0]},
           'object_hand_contact_coverage':{'object_rows':spec['object_bodies'],
                'hand_body_count':len(hand_filter_indices),'pair_count':sum(len(p) for p in part_hand_patches.values()),
                'complete':True,'source':'actual PhysX contact rows and exact hand-body filters'},
           'opposed_contact_force_cosine':cosine,'opposition_status':'UNVALIDATED',
           'contact_force_matrix_N':support_matrix.tolist()}
        f['object_sleep_states']=sleep_states
        f['contact_measurements_valid']=not any(sleep_states.values())
        for pairs in part_hand_patches.values():
            for patch in pairs.values():patch['valid']=f['contact_measurements_valid']
        if record:
            trace.append(f);stream.write(json.dumps(f,allow_nan=False)+'\n');stream.flush()
        return f
    def advance(target,duration,label):
        nonlocal clock,tick,phase,command
        phase=label;start=command.copy();steps=max(1,round(duration/DT))
        for i in range(steps):
            u=(i+1)/steps;u=u*u*(3-2*u)
            robot.set_dof_position_targets((start+(target-start)*u)[None])
            observed=step_clock.before_command()
            SimulationManager.step();step_clock.verify_command(observed)
            clock=step_clock.time;tick+=1
            if velocity_series is not None:velocity_series.append(velocity_reader.read(tick,clock,phase))
            if tick%4==0:sample()
        command=target.copy()
    autonomous=None;callback_control=None;environment=None;direct_close_roundoff=None
    try:
        if args.mode=='velocity_diagnostic':
            from arctic_velocity_diagnostic import RuntimeReadback,VelocitySeries
            velocity_reader=RuntimeReadback(SimulationManager,active_stage,bodies,robot,passive_object,contacts,
                             spec,paths,DT,world_centers_of_mass,measured_contact_patch,velocity_matrix)
            write(args.out/'velocity_diagnostic_preflight.json',velocity_reader.preflight)
            velocity_series=VelocitySeries(args.out/'velocity_diagnostic_tail.jsonl.gz',DT,tail_seconds=4.)
        advance(command,1.,'initial_settle');initial=trace.tail[-1]
        initialization['precontrol_angle_rad']=initial['passive_object_joint_positions_rad'][0]
        initialization['precontrol_observation_time_s']=initial['t']
        initialization['subsequent_joint_motion_source']='passive_dynamics_no_targets_or_state_writes'
        write(args.out/'object_initialization.json',initialization)
        target=command.copy()
        if args.mode=='astra':
            if json.loads(Path(spec['config']).read_text()).get('task_rules',{}).get('require_lift') is not False:
                raise RuntimeError('Reviewed Astra task semantics require the unchanged nonlifting source contract')
            from arctic_autonomous_policy import AutonomousPlanner,build_task,response_schema,run_loop
            from arctic_policy_env import ArcticPolicyEnvironment
            task=build_task(args.number,spec['source']['source_sample'],args.frozen_contract_sha256,
                           workspace_limit_m=args.workspace_limit_m,max_decisions=args.max_decisions,
                           max_actions=args.max_actions,max_sim_seconds=args.max_sim_seconds,
                           motor_capabilities=spec.get('motor_capabilities'))
            from v2d_profile_handoff import attach_public_handoff
            profile_context=attach_public_handoff(task,ROOT)
            planner=AutonomousPlanner(args.planner_spool,task,response_schema(args.workspace_limit_m,motor_capabilities=spec.get('motor_capabilities')),
                                      timeout=args.planner_timeout,max_decisions=args.max_decisions)
            environment=None;status='error'
            try:
                environment=ArcticPolicyEnvironment(spec,names,lambda:sample(record=False),
                      lambda:command.copy(),advance,bounded_hand_target,args.out/'autonomous_events.json',
                      sim_budget=args.max_sim_seconds,close_fraction=args.closure_fraction,
                      terminal_hold=args.final_hold_duration,physics_step_s=DT,
                      max_actions=args.max_actions,max_decisions=args.max_decisions,
                      decision_count=lambda:len(planner.decisions))
                environment.record([])
                result=run_bounded_astra_loop(environment,planner,run_loop,
                      max_actions=args.max_actions,max_sim_seconds=args.max_sim_seconds)
                status=result['status']
            finally:
                planner.close(status)
                autonomous={'status':status,'model':'gpt-6-astra','reasoning_effort':'medium',
                    'model_calls':len(planner.decisions),'validated_model_decisions':len(planner.decisions),
                    'model_calls_definition':'receipt_validated_policy_decisions_only',
                    'policy_finished_with_done':bool(environment is not None and environment.finished),
                    'planner_attempt_folder':str(planner.folder),'policy_budget_sim_seconds':args.max_sim_seconds,
                    'policy_elapsed_sim_seconds':clock-environment.start_time if environment else 0.,
                    'source_persona_outcome':'NOT_VALIDATED','designed_persona_outcome':'N/A'}
                if profile_context is not None:
                    autonomous['profile_handoff']=profile_context
                write(args.out/'autonomous_status.json',autonomous)
        elif args.mode=='velocity_diagnostic':
            from arctic_policy_env import ArcticPolicyEnvironment
            replay_index=0
            environment=ArcticPolicyEnvironment(spec,names,lambda:sample(record=False),lambda:command.copy(),
                lambda target,duration,label:advance(target,duration,f'zero_model_diagnostic:{replay_index:02d}:'+label.split(':')[-1]),
                bounded_hand_target,args.out/'unused_diagnostic_autonomous_events.json',
                sim_budget=180.,close_fraction=.9,terminal_hold=2.,physics_step_s=DT,max_actions=12,max_decisions=6)
            controls=[]
            for replay_index,action in enumerate(args.velocity_diagnostic_plan['actions']):
                start=clock;result=environment.execute(action)
                controls.append({'index':replay_index,'action':action,'start_s':start,'end_s':clock,'result':result})
            callback_control={'kind':'ZERO_MODEL_RECORDED_ACTION_REPLAY_DIAGNOSTIC_NOT_ASTRA',
                'model_calls':0,'source':args.velocity_diagnostic_plan,'events':controls}
            write(args.out/'velocity_diagnostic_action_replay.json',callback_control)
        elif args.control_via_policy_env:
            from arctic_policy_env import ArcticPolicyEnvironment
            sequence=scripted_interface_actions(args)
            environment=ArcticPolicyEnvironment(spec,names,lambda:sample(record=False),
                  lambda:command.copy(),
                  lambda target,duration,label:advance(target,duration,'scripted_control:'+label.split(':')[-1]),
                  bounded_hand_target,args.out/'scripted_interface_controls.json',
                  sim_budget=180.,close_fraction=.9,terminal_hold=2.,physics_step_s=DT,
                  max_actions=max(12,len(sequence)))
            controls=[]
            for action in sequence[:-1]:
                start=clock;result=environment.execute(action)
                controls.append({'index':len(controls),'action':action,'start_s':start,'end_s':clock,'result':result})
                if result['status']!='success':break
            start=clock;result=environment.execute(sequence[-1])  # hold current targets; never fallback manipulation
            controls.append({'index':len(controls),'action':sequence[-1],'start_s':start,'end_s':clock,'result':result})
            callback_control={'kind':'scripted_physical_interface_control','model_calls':0,'events':controls}
            write(args.out/'scripted_interface_controls.json',callback_control)
        elif args.mode=='close_hand':
            if args.neutral_preshape:
                target=bounded_hand_target(target,names,spec['hand_joint_limits_rad'],
                                           {name:0. for name in spec['hand_joint_limits_rad']})
                advance(target,2.,'neutral_motor_preshape')
            if args.approach_plan:
                for index,waypoint in enumerate(args.approach_plan['waypoints']):
                    for axis,value in zip('xyz',waypoint['offset_xyz_m']):
                        target[names.index('drive_'+axis)]=value
                    advance(target,waypoint['duration_s'],'motor_waypoint_'+str(index))
            elif any((args.approach_x,args.approach_y,args.approach_z)):
                for axis,value in zip('xyz',(args.approach_x,args.approach_y,args.approach_z)):
                    target[names.index('drive_'+axis)]=value
                advance(target,args.approach_duration,'motor_xyz_approach')
            if args.neutral_preshape:
                target,direct_close_roundoff=reviewed_close_motor_target(target,names,spec,args.closure_fraction)
            else:
                for j,name in enumerate(names):
                    if name.endswith(('MCP_FE','CMC_FE')):target[j]=.7
                    elif name.endswith(('PIP','IP')):target[j]=1.2
                    elif name.endswith('DIP'):target[j]=.7
            advance(target,2.,'close_hand')
        else:advance(target,2.,'no_action')
        if args.mode not in ('astra','velocity_diagnostic') and not args.control_via_policy_env:advance(target,args.final_hold_duration,'final_hold')
    finally:
        trace_context.close()
        if velocity_series is not None and velocity_series.count:velocity_summary=velocity_series.finish()
        write(args.out/'physics_clock_audit.json',{'clock_source':'sum_of_verified_PhysX_step_callback_dt',
              'callback_events':step_clock.events,'callback_dt_s':DT,'callback_time_s':step_clock.time,
              'commanded_steps':tick,'issues':step_clock.issues,
              'sdk_clock_raw':SimulationManager.get_simulation_time(),
              'sdk_steps_raw':SimulationManager.get_num_physics_steps(),
              'all_commanded_steps_had_one_callback':tick==step_clock.events and not step_clock.issues})
        subscription.unsubscribe()
        write(args.out/'subscription_cleanup.json',{'status':'physics_step_subscription_unsubscribed',
                                                   'after_callback_events':step_clock.events})
    # Fixed measured tail >=0.5s; no float cutoff, retiming or passing-window search.
    final=completion_window(trace.tail)
    binding=fixed_grasp_binding(spec)
    pair=[binding['hand_body'],binding['object_body']]
    config=json.loads(Path(spec['config']).read_text())
    from arctic_grasp_measurements import SCHEMA_V2
    from arctic_grasp_quality import check_quality
    telemetry={'schema_version':SCHEMA_V2,'sample':config['sample'],
               'provenance':{'kind':'robot_execution','run_id':args.out.name,'producer':'arctic_grasp_physx_contact_probe_v1','clock':'measured'},
               'control':{'actuation':'joint_motor_targets','object_motion':'dynamic_contact','direct_state_writes':False,
                          'audit_scope':'after_declared_reset_boundary',
                          'teleportation':False,'kinematic_state_replay':False,'object_kinematic':False},
               'initial':export_telemetry_frame(initial,binding),'final_window':[export_telemetry_frame(f,binding) for f in final]}
    if args.number in grab_registry.USE_IDS:
        from arctic_use_subaction_b05 import score_trace
        scored=score_trace(config,raw_path,spec['object_bodies'])
    else:scored=evaluate(config,telemetry,binding)
    initial_penetration=trace.initial_penetration_max
    no_initial_overlap=initial_penetration<=.002
    report={'scope':spec['scope'],'mode':args.mode,'physics_engine':engine,'physical_execution_completed':True,
            'initial_contact_penetration_max_m':initial_penetration,'initial_overlap_guard_pass':no_initial_overlap,
            'strict_task_outcome':scored['task_outcome'] if no_initial_overlap else 'NOT_EVALUABLE',
            'unchanged_checker_outcome':scored['task_outcome'],'checker':scored,'model_calls':0,
            'physical_quality':check_quality(final,{'selected_body':spec['contact_body'],
                'opposing_body':spec['thumb_contact_body'],'object_body':spec['grasp_object_body'],
                'object_bodies':spec['object_bodies']}),
            'source_persona_outcome':'NOT_VALIDATED','designed_persona_outcome':'N/A',
            'trace_sha256':sha(raw_path),'trace_file':raw_path.name,'trace_encoding':'gzip-jsonl',
            'trace_cache_capacity':trace.capacity,'trace_cache_retained_frames':len(trace.tail),
            'simulation_time_s':clock,'frames':trace.count,
            'clock_source':'sum_of_verified_PhysX_step_callback_dt',
            'sdk_clock_raw':SimulationManager.get_simulation_time(),
            'physical_step_callback_count':step_clock.events,
            'contact_measurement_configuration':spec['contact_measurement_configuration'],
            'solver_configuration':spec['solver_configuration'],
            'sleeping_object_observation_count':trace.sleeping_count,
            'invalid_contact_observation_count':trace.invalid_count,
            'contact_force_initial_N':initial['hand_contact_force_N'],
            'contact_force_final_min_N':min(f['hand_contact_force_N'] for f in final),
            'force_gain_final_min_N':min(f['hand_contact_force_N']-initial['hand_contact_force_N'] for f in final),
            'contact_slip_final_max_m_s':max(f['contact_slip_speed_m_s'] for f in final),
            'selected_contact_pair':pair,'joint_names':names,'limitations':spec['limitations'],
            'classification':('Astra_medium_skill_planning_in_authored_table_supported_fixture'
                    if args.mode=='astra' else 'physical_control_not_Astra_and_not_source_full_reconstruction')}
    if autonomous:report.update(autonomous=autonomous,**{k:autonomous[k] for k in
                    ['model_calls','model_calls_definition','validated_model_decisions','policy_elapsed_sim_seconds']})
    if callback_control:report['scripted_interface_control']=callback_control
    if args.mode=='velocity_diagnostic':
        report.update(velocity_diagnostic=velocity_summary,diagnostic_only=True,
            velocity_diagnostic_helper_sha256=sha(ROOT/'scripts/arctic_velocity_diagnostic.py'),
            new_Astra_inference_evidence=False)
    report.update(object_initialization=initialization,seed=None,seed_status='unseeded')
    if args.contact_ablation:report['contact_ablation']={'hand_object_pairs_filtered':True,'negative_control_only':True}
    report['opposed_contact_diagnostic']={'status':'UNVALIDATED','selected_body':spec['contact_body'],
                  'thumb_body':spec['thumb_contact_body'],'opposing_grasp_validated':False,
                  'selected_force_final_min_N':min(f['selected_contact_patch']['normal_force_N'] for f in final),
                  'thumb_force_final_min_N':min(f['thumb_contact_patch']['normal_force_N'] for f in final),
                  'thumb_slip_final_max_m_s':max(f['thumb_contact_patch']['slip_speed_m_s'] for f in final)}
    report['motor_profile']={'neutral_preshape':args.neutral_preshape,
                  'closure_fraction_of_first_frame_shape':args.closure_fraction if args.neutral_preshape else None,
                  'explicit_motor_waypoints':args.approach_plan,
                  'trajectory_reference':'none_first_frame_only'}
    if direct_close_roundoff is not None:
        report['motor_profile']['close_target_numerical_zero']=direct_close_roundoff
    elif environment is not None:
        from arctic_motor_skills import MOTOR_ZERO_EPS_RAD
        report['motor_profile']['close_target_numerical_zero']={
            'absolute_zero_epsilon_rad':MOTOR_ZERO_EPS_RAD,'corrections':environment.close_target_roundoff,
            'scope':'Controller target roundoff only; original source arrays and native joint limits unchanged.'}
    write(args.out/'telemetry.json',telemetry);write(args.out/'binding.json',binding)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--number',type=int,choices=sorted(SUPPORTED),default=406)
    p.add_argument('--mode',choices=['no_action','close_hand','astra','velocity_diagnostic'],default='no_action')
    p.add_argument('--contact-link',default='right_index_PP')
    p.add_argument('--thumb-contact-link',default='right_thumb_DP',help='Exact opposing rigid body; no descendant contact fallback')
    p.add_argument('--grasp-object-part',choices=['base','top'],default='base',help='Prospectively fixed native part for grasp force, slip and relative pose')
    p.add_argument('--enable-wrist-rotation',action='store_true',help='Author three optional robot wrist motor joints; zero angles retain source palm orientation')
    p.add_argument('--neutral-preshape',action='store_true',help='Explicit motor opening before approach; close toward a fraction of the first-frame shape')
    p.add_argument('--closure-fraction',type=float,default=.4,help='With neutral preshape only: fraction [0,1] of initial finger configuration; original joint limits still enforced')
    p.add_argument('--workspace-limit-m',type=float,default=.08)
    p.add_argument('--solver-profile',choices=['baseline','articulation_32_8','tgs_external_forces_each_iteration','pgs'],default='baseline',
                   help='Prospectively frozen solver condition; never a checker/metric override')
    for axis in 'xyz':p.add_argument('--approach-'+axis,type=float,default=0.)
    p.add_argument('--approach-duration',type=float,default=5.)
    p.add_argument('--final-hold-duration',type=float,default=1.,help='Prospectively fixed motor hold before scoring the unchanged final tail')
    p.add_argument('--approach-waypoints',type=Path,help='Frozen explicit motor-waypoint JSON for a physical control; no reference replay')
    p.add_argument('--prepared-scene',type=Path,help='Fresh CPU build-only directory from this exact driver revision')
    p.add_argument('--build-only',action='store_true')
    p.add_argument('--sdk-shutdown',choices=['full','fast'],default='full',
                   help='Explicit SDK worker exit mode; fast is a recorded workaround, not a full-cleanup fix')
    p.add_argument('--planner-spool',type=Path)
    p.add_argument('--control-via-policy-env',action='store_true',help='Run explicit zero-model physical controls through the measured callback interface')
    p.add_argument('--control-actions',type=Path,help='Explicit zero-model scripted motor controls; never model inputs or automatic policy fallback')
    p.add_argument('--contact-ablation',action='store_true',help='Negative control only: filter every hand/object contact pair; never allowed with a model')
    p.add_argument('--velocity-diagnostic-events',type=Path,help='Bounded zero-model replay of recorded executed motor actions; never model inputs')
    p.add_argument('--frozen-contract-sha256')
    p.add_argument('--planner-timeout',type=float,default=180.)
    p.add_argument('--max-decisions',type=int,default=6)
    p.add_argument('--max-actions',type=int,default=12)
    p.add_argument('--max-sim-seconds',type=float,default=180.)
    args=p.parse_args();args.out=args.out.resolve()
    if not math.isfinite(args.workspace_limit_m) or not 0 < args.workspace_limit_m <= 1.2:p.error('workspace-limit-m must be within (0,1.2]')
    if any(not math.isfinite(v) or abs(v)>args.workspace_limit_m for v in (args.approach_x,args.approach_y,args.approach_z)):p.error('XYZ approach must be finite and inside the authored motor workspace')
    if not math.isfinite(args.approach_duration) or not 1. <= args.approach_duration <= 15.:p.error('approach-duration must be within [1,15] seconds')
    if not math.isfinite(args.final_hold_duration) or not 1.<=args.final_hold_duration<=5.:p.error('final-hold-duration must be within [1,5] seconds')
    if args.mode=='no_action' and any((args.approach_x,args.approach_y,args.approach_z)):p.error('no_action must keep all initial motor targets')
    if args.mode=='no_action' and args.neutral_preshape:p.error('no_action cannot enable a motor preshape')
    if args.mode=='no_action' and args.approach_waypoints:p.error('no_action cannot enable motor waypoints')
    if args.approach_waypoints and any((args.approach_x,args.approach_y,args.approach_z)):
        p.error('Explicit waypoints and a direct XYZ approach are mutually exclusive')
    args.approach_plan=None
    args.control_plan=None
    if args.control_actions:
        if (args.mode!='close_hand' or not args.control_via_policy_env or args.build_only
                or args.neutral_preshape or args.approach_waypoints or any((args.approach_x,args.approach_y,args.approach_z))
                or args.prepared_scene is None):
            p.error('Explicit control actions require a prepared zero-model callback control, without automatic motor routines')
        try:
            args.control_actions=args.control_actions.resolve()
            prepared_spec=json.loads((args.prepared_scene/'scene.json').read_text())
            args.control_plan=read_control_actions(args.control_actions,args.workspace_limit_m,prepared_spec.get('motor_capabilities'))
        except (OSError,ValueError,TypeError,KeyError) as exc:p.error('Invalid explicit control file: '+str(exc))
    if args.approach_waypoints:
        try:args.approach_plan=read_motor_waypoints(args.approach_waypoints,args.workspace_limit_m)
        except (OSError,ValueError,TypeError) as exc:p.error('Invalid motor waypoint file: '+str(exc))
    if not math.isfinite(args.closure_fraction) or not 0.<=args.closure_fraction<=1.:p.error('closure-fraction must be within [0,1]')
    if not args.neutral_preshape and not args.control_plan and args.mode not in ('astra','velocity_diagnostic') and args.closure_fraction!=.4:p.error('closure-fraction requires explicit neutral-preshape')
    if (not 1<=args.max_decisions<=20 or not 1<=args.max_actions<=80
            or not math.isfinite(args.max_sim_seconds) or not 2.<=args.max_sim_seconds<=180.
            or not math.isfinite(args.planner_timeout) or not 10.<args.planner_timeout<=600.):
        p.error('Invalid prospective policy decision/action/simulation/deadline budget')
    if args.contact_ablation and (args.mode=='astra' or args.build_only or args.number not in grab_registry.USE_IDS):
        p.error('Contact ablation is a zero-model negative control for the authored subaction clips')
    permit=None
    args.velocity_diagnostic_plan=None
    if args.mode=='velocity_diagnostic':
        if (args.number!=412 or args.build_only or args.control_via_policy_env or args.neutral_preshape
                or args.grasp_object_part!='base' or args.enable_wrist_rotation or args.control_plan
                or args.approach_plan or any((args.approach_x,args.approach_y,args.approach_z))
                or args.workspace_limit_m!=1.2 or args.closure_fraction!=.9 or args.final_hold_duration!=2.
                or args.contact_link!='right_index_PP' or args.thumb_contact_link!='right_thumb_elastomer'
                or not args.velocity_diagnostic_events):p.error('Velocity diagnostic requires exact412 primitive and an explicit recorded action file')
        from arctic_velocity_diagnostic import load_action_replay
        try:args.velocity_diagnostic_plan=load_action_replay(args.velocity_diagnostic_events,args.workspace_limit_m)
        except (OSError,ValueError,TypeError,KeyError) as exc:p.error('Invalid zero-model diagnostic actions: '+str(exc))
    elif args.velocity_diagnostic_events:p.error('Recorded diagnostic actions are disallowed outside zero-model diagnostic mode')
    if args.control_via_policy_env:
        if (args.mode=='astra' or args.final_hold_duration!=2.
                or args.workspace_limit_m!=1.2 or (args.mode=='close_hand' and args.closure_fraction!=.9)):
            p.error('Callback controls require the frozen zero-model primitive configuration')
        try:scripted_interface_actions(args)
        except ValueError as exc:p.error(str(exc))
    if args.mode=='astra':
        if args.build_only:p.error('Prepare the CPU fixture separately in a physical-control mode')
        if (args.neutral_preshape or args.approach_plan or any((args.approach_x,args.approach_y,args.approach_z))):
            p.error('Astra must choose its own motor actions; automatic preshape/approach is disallowed')
        if args.closure_fraction!=.9 or args.final_hold_duration!=2. or args.workspace_limit_m!=1.2:
            p.error('Astra requires the frozen closing/hold/workspace primitive configuration')
        if not args.planner_spool or not args.frozen_contract_sha256:
            p.error('Use the guarded Astra supervisor with a frozen contract and broker spool')
        try:permit=model_contract(args)
        except (OSError,ValueError,TypeError,KeyError) as exc:p.error('Invalid guarded model permit: '+str(exc))
    elif args.planner_spool or args.frozen_contract_sha256:
        p.error('Physical controls cannot silently consume model/broker arguments')
    if not args.build_only and args.prepared_scene is None:p.error('Physical controls require a separately CPU-authored --prepared-scene')
    if args.out.exists():p.error('Use a fresh output directory')
    args.out.mkdir(parents=True)
    source=Path(__file__);report={'scope':scope_for(args.number),'status':'STARTING','producer_sha256':sha(source),'task_outcome':'NOT_RUN','model_calls':0}
    report['execution_dependency_sha256']={rel:sha(ROOT/rel) for rel in EXECUTION_DEPENDENCIES}
    if permit:report.update(model_contract=permit,model_calls_definition='receipt_validated_policy_decisions_only')
    app=None;worker_exit_code=1
    try:
        if args.build_only:
            spec=build_scene(args.out/'initial.usda',contact_link=args.contact_link,workspace_limit=args.workspace_limit_m,
                             number=args.number,thumb_contact_link=args.thumb_contact_link,solver_profile=args.solver_profile,
                             grasp_object_part=args.grasp_object_part,enable_wrist_rotation=args.enable_wrist_rotation);write(args.out/'scene.json',spec)
            report.update(status='BUILT_ONLY_NOT_EXECUTED',scene=spec,
                          scene_sha256=sha(args.out/'initial.usda'),scene_spec_sha256=sha(args.out/'scene.json'))
            worker_exit_code=0;return 0
        spec=load_prepared_scene(args.prepared_scene,args.out,contact_link=args.contact_link,workspace_limit=args.workspace_limit_m,
                                 number=args.number,thumb_contact_link=args.thumb_contact_link,solver_profile=args.solver_profile,
                                 grasp_object_part=args.grasp_object_part,enable_wrist_rotation=args.enable_wrist_rotation)
        from isaacsim import SimulationApp
        gpu=int(os.getenv('ISAAC_GPU_INDEX','0'))
        fast=args.sdk_shutdown=='fast'
        app=create_sdk_app(SimulationApp,{'headless':True,'multi_gpu':False,'active_gpu':gpu,'physics_gpu':gpu,
                           'limit_cpu_threads':4,'create_new_stage':False,'fast_shutdown':fast,
                           'extra_args':['--/renderer/multiGpu/enabled=false','--/app/fastShutdown='+str(fast).lower()]},
                          experience=os.getenv('PRB_ISAAC_EXPERIENCE',''))
        import carb.settings
        actual_fast=carb.settings.get_settings().get_as_bool('/app/fastShutdown')
        report['sdk_shutdown']={'requested_mode':args.sdk_shutdown,'configured_fast_shutdown':fast,
                                'effective_fast_shutdown':actual_fast,'full_cleanup_fixed':False}
        if actual_fast!=fast:raise RuntimeError('Effective Kit shutdown mode differs from the frozen worker configuration')
        import omni.kit.app
        manager=omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate('isaacsim.core.experimental.prims',True)
        report.update(simulate(args,app,spec));report['status']='PHYSICAL_CONTROL_COMPLETED'
        worker_exit_code=0
        return 0
    except Exception as exc:
        report.update(status='ERROR',error=repr(exc),traceback=traceback.format_exc());print(report['traceback'],flush=True);return 1
    finally:
        if args.mode=='astra':
            status_path=args.out/'autonomous_status.json'
            if status_path.is_file():
                try:
                    status=json.loads(status_path.read_text())
                    report.update(autonomous=status,**{key:status[key] for key in
                        ['model_calls','validated_model_decisions','model_calls_definition','policy_elapsed_sim_seconds']})
                except (OSError,ValueError,KeyError):
                    worker_exit_code=1;report['autonomous_status_error']='Cannot read complete policy-decision evidence'
        report['arguments']={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
        report['worker_exit_code_requested']=worker_exit_code
        trace_path=args.out/'trace.jsonl.gz'
        if 'trace_file' not in report and trace_path.is_file():
            # An error report still names the lossless partial trace it left behind.
            report.update(trace_file=trace_path.name,trace_encoding='gzip-jsonl',trace_sha256=sha(trace_path))
        try:
            write(args.out/'verification.json',report)
            print('ARCTIC_GRASP_PROBE',json.dumps({k:report.get(k) for k in ['status','strict_task_outcome','model_calls']}),flush=True)
        except BaseException:
            # A result-write failure must not reach the SDK's default exit 0.
            if app:app.close(wait_for_replicator=False,skip_cleanup=False,exit_code=1)
            raise
        if app:finish_sdk_worker(app,args.out,shutdown=args.sdk_shutdown,exit_code=worker_exit_code)


if __name__=='__main__':raise SystemExit(main())
