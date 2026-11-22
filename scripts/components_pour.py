"""Measured PBD water pour with the source-locked jug on a joint-driven stage.

The jug of clips 120/159 is rigidly mounted on an X/Y/Z + tilt stage; the planner and the
scripted controls command stage joint targets and nothing else once physics runs. In the
default stage mode (kinematic_targets) the jug is a kinematic rigid body: its world pose is
computed from the commanded joint vector with the stage kinematics and written every physics
step with RigidBodyView.set_kinematic_targets, the prescribed-motion path the source-locked
replays use for their kinematic hand, so the PBD water meets a vessel that cannot jitter. The
previous fixture, a driven /World/PourStage articulation holding the dynamic jug through a
fixed-joint mount, stays selectable (dynamic_articulation). Vessels, handle, water, materials
and step size are the recorded object fixture; no source motion is replayed, no cup or
particle pose is written, and the unchanged upstream water-transfer rules score the run.
PhysX is loaded and started on the authored stage the way the source-locked validator does
it (no World.reset warm-up steps, no default-state teleport), and the authored state is
asserted before the first recorded step.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,math,os,platform,shutil,signal,traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pour_water_scoring import bound_water_config,quantities,score,upstream_check

ROOT=Path(__file__).resolve().parents[1]
SOURCE_BYTES=Path(__file__).read_bytes()
SCOPE='AUTHORED_JOINT_DRIVEN_POUR_STAGE_SOURCE_LOCKED_JUG_GPU_PBD_WATER'
EMBODIMENT='joint_driven_pour_stage_holding_source_locked_jug_fixture'
CLIPS={120:'S00_split2_label056',159:'S03_split2_label036'}
FIXTURES=ROOT/'motion_player/task_models/groups/pour_water/source_locked'
STAGE='/World/PourStage';PITCHER='/World/SourceSceneCandidate/Objects/pitcher';CUP='/World/SourceSceneCandidate/Objects/receiving_cup'
TABLE_TOP='/World/SourceSceneCandidate/Supports/cup_table/Top';PARTICLES='/World/MaterialParticles'
JOINTS=['joint_x','joint_y','joint_z','tilt']
TESTED_SCRIPTS=['components_pour.py','pour_water_scoring.py','interaction_scoring.py','v2d_autonomous_policy.py']
DT=1/480;SAMPLE_EVERY=24                      # 0.05 s samples <= max_gap_s 0.1 (pour_water.json)
EPISODE_S=120.;MAX_ACTIONS=40;DEFAULT_MAX_DECISIONS=15
MOVE_S=2.;TILT_S=1.5;POUR_RAMP_S=1.5;POUR_RETURN_S=1.;DONE_SETTLE_S=1.5;OBSERVE_S=.05
POUR_TILT_DEG=80.;POUR_MAX_TILT_DEG=90.;RETURN_TILT_DEG=60.;POUR_COMMAND_TILT_DEG=70.
LOOKAHEAD_S=.5;FILL_TOLERANCE_ML=10.;ESCALATION_DEG=2.5;ESCALATION_EVERY_S=.75;ESCALATION_RAMP_S=.25;STALL_RATE_ML_S=1.  # escalate on a short projected fill; a stall ends the dwell only at 90 deg
STILL_LINEAR_M_S=.001;STILL_ANGULAR_RAD_S=.01   # food runner thresholds on measured joint differences
RIM_RADIUS_M=.032;RIM_HEIGHT_M=.16;WALLS=24      # outer apothem and height of the 24 wall plates
LIP_HEIGHT_ABOVE_RIM_M=.04;CUP_OUTER_RADIUS_M=.05;CLEARANCE_MIN_M=.005
TILT_TARGETS={'tilt_060':60.,'tilt_070':70.,'tilt_075':75.,'tilt_080':80.,'tilt_085':85.,'tilt_090':90.}
FILL_TARGETS={'cup_110ml':110.,'cup_170ml':170.}
MOVE_TARGETS=['above_cup','start']
BANDS={'A':(90.,130.),'B':(160.,None)}
PERSONA_SOURCE='designed_explicit_preference_not_source_identity';PERSONA_VERSION='pour_persona_v1'
INSTRUCTION={'A':'Hold the jug still for at least 2 seconds before the first tilt or pour command, then fill the glass to about 110 mL (90-130 mL).',
             'B':'Begin pouring without a deliberate pause exceeding 0.25 seconds and fill the glass to at least 160 mL.'}
DRIVES=dict(linear=(20000.,300.,150.),angular=(1000.,40.,20.))  # dynamic_articulation drives: stiffness, damping, max force; angular per degree (UsdPhysics)
# Stage modes. kinematic_targets (default): the derived layer only sets physics:kinematicEnabled on the jug; the runner computes the
# jug pose from the commanded joint vector (stage_pose, the same kinematics the articulation realizes) and writes it every physics
# step with RigidBodyView.set_kinematic_targets, so the water meets a prescribed-motion vessel; no articulation, joint or drive is in
# the scene. dynamic_articulation: the previous fixture, /World/PourStage (3 prismatic + 1 revolute drives) holding the dynamic jug
# through the fixed-joint mount. Four GPU gates of that variant (B05 2500315/2500317 with the jug as an articulation link, 2502137 and
# 2506646/2506648 with the RigidBody jug and the validator start) kicked the fluid within the first 24 steps (bulk p99 23 mm, 2-6
# particles at the 3 m/s clamp) although the authored state was preserved exactly before the first step; the 20000 N/m drive on a
# 0.08 kg jug (period about 6 steps at 1/480 s) is the remaining suspect, and a kinematic body cannot be excited by its contacts.
STAGE_MODES=('kinematic_targets','dynamic_articulation');STAGE_MODE='kinematic_targets'
JUG_PHYSICS_OBJECT={'kinematic_targets':'Kinematic','dynamic_articulation':'RigidBody'}  # declared label; omni.physics.tensors reports RigidBody for both
COMMAND_PATH={'kinematic_targets':'RigidBodyView.set_kinematic_targets(stage_pose(joint targets)) every physics step',
              'dynamic_articulation':'Articulation.set_joint_position_targets(joint targets) every physics step'}
MOUNT_EXCLUDED_FROM_ARTICULATION=True  # dynamic_articulation: the mount is a PhysX fixed joint, the jug is not an articulation link (B05 2500315/2500317 had it as one)
KINEMATIC_TRACKING_TOL_M=1e-3  # a kinematic jug farther than this from its commanded pose at a sample is a broken fixture, not a trial
# Physics starts the way validate_source_locked_cases_isaac.py starts it, not through World.reset(): reset runs two unrecorded
# 1/480 s steps and then teleports every wrapped prim to its default state. With the RigidBody jug (B05 2502137) the first
# recorded sample still showed the same kick as before (bulk p99 23.6 mm in 26 steps, 3 particles at the 3 m/s clamp), so the
# start sequence is the last init difference to the recorded replays; the authored state is asserted before the first step.
INIT_SEQUENCE='validator_no_warmup';PRESERVATION_TOL_M=1e-6;PRESERVATION_TOL_SPEED_M_S=1e-7
ASSUMPTIONS=['Jug is rigidly mounted on a joint-driven stage (kinematic mount by default: the jug follows the commanded joint trajectory exactly); grasp acquisition is not evaluated',
             'Object-only source-locked fixture: vessels, handle, water, materials and step size as recorded; no source motion replay',
             'Water is authored equal-volume PBD particles, not calibrated continuum water',
             'Designed A/B preferences are benchmark-authored; released user metadata preserved separately',
             'Per-clip scene: persona comparison is within one clip, the fixtures are not shared-scene eligible']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def task_key(clip):return f'v2d_clip{clip}_pour_components'
def write_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,default=lambda o:o.tolist() if hasattr(o,'tolist') else str(o))+'\n');os.replace(tmp,path)
def released_user_information(row):
    return {k:copy.deepcopy(row[k]) for k in ['user_id','source_subject_id','explicit_persona','available_user_metadata','persona_evidence','condition','metadata'] if k in row}
def rotation(q):return Rotation.from_quat(np.asarray(q,float)[[1,2,3,0]]).as_matrix()
def quat_wxyz(matrix):q=Rotation.from_matrix(np.asarray(matrix,float)).as_quat();return np.r_[q[3],q[:3]]
def tilt_deg(q):return float(np.degrees(np.arccos(np.clip(rotation(q)[2,2],-1.,1.))))
def rotation_error_deg(q_wxyz,reference_wxyz):
    """Angle between two orientations; normalizes and stays well conditioned for small angles (2 acos|q.qc| turns float32 rounding into 0.01 deg)."""
    a=Rotation.from_quat(np.asarray(q_wxyz,float)[[1,2,3,0]]);b=Rotation.from_quat(np.asarray(reference_wxyz,float)[[1,2,3,0]]);return float(np.degrees((a*b.inv()).magnitude()))
def window_start(times,initial_index,hold):
    """Completion window of pour_water_scoring: the last hold_s plus one earlier frame, after the initial frame."""
    t=np.asarray(times,float);return max(initial_index+1,int(np.searchsorted(t,t[-1]-hold,side='right')-1))


def rim_points(position,q,radius=RIM_RADIUS_M,height=RIM_HEIGHT_M,n=WALLS):
    a=np.arange(n)*2*np.pi/n;local=np.c_[radius*np.cos(a),radius*np.sin(a),np.full(n,height)]
    return np.asarray(position,float)+local@rotation(q).T
def lowest_lip(position,q):pts=rim_points(position,q);return pts[int(pts[:,2].argmin())]
def static_spill_angle_deg(volume_ml,vessel):
    """Tilt at which a level free surface touches the lowest rim point; valid while the surface clears the bottom."""
    n=vessel['wall_count'];a=vessel['inner_apothem_m'];fill=volume_ml*1e-6/(n*a*a*np.tan(np.pi/n))
    return float(np.degrees(np.arctan((vessel['rim_z_m']-vessel['inner_bottom_z_m']-fill)/a)))


def stage_geometry(pitcher_position,pitcher_quaternion_wxyz,cup_position,grip_local):
    """Stage frame: tilt axis = z x (horizontal jug axis), so rotation keeps the same lowest rim vertex."""
    P0=np.asarray(pitcher_position,float);R0=rotation(pitcher_quaternion_wxyz);C=np.asarray(cup_position,float)
    a=R0[:,2];h=np.r_[a[:2],0.]
    if np.linalg.norm(h)<1e-6:raise ValueError('Upright jug has no pour direction')
    h=h/np.linalg.norm(h);t=np.cross([0.,0.,1.],h);Pg=P0+R0@np.asarray(grip_local,float)
    return dict(pitcher_position=P0,pitcher_rotation=R0,cup_position=C,grip_anchor=Pg,jug_axis=a,pour_direction=h,tilt_axis=t,
                tilt_zero_deg=tilt_deg(pitcher_quaternion_wxyz),joint_frame=np.c_[t,-h,[0.,0.,1.]])
def jug_pose(geo,joints_xyz,tilt):
    """Rigid jug pose for stage translations joints_xyz (m) and an absolute tilt (deg) about the grip anchor."""
    Rt=Rotation.from_rotvec(np.radians(tilt-geo['tilt_zero_deg'])*geo['tilt_axis']).as_matrix()
    return geo['grip_anchor']+Rt@(geo['pitcher_position']-geo['grip_anchor'])+np.asarray(joints_xyz,float),Rt@geo['pitcher_rotation']
def stage_pose(geo,tilt0,q,index):
    """World pose (position, quaternion wxyz) of the mounted jug for a stage joint vector: prismatic metres, tilt radians relative to tilt0.

    The kinematics the derived articulation realizes: translate by the prismatic joints, rotate about the grip anchor around the
    tilt axis. At the zero joint vector it is the authored jug pose. In kinematic_targets mode this pose is the per-step command.
    """
    q=np.asarray(q,float);P,R=jug_pose(geo,[q[index['joint_'+a]] for a in 'xyz'],tilt0+math.degrees(q[index['tilt']]));return P,quat_wxyz(R)
def kinematic_target(position,q_wxyz):
    """One RigidBodyView.set_kinematic_targets row: x y z qx qy qz qw, float32, shape (1, 7)."""
    q=np.asarray(q_wxyz,float);return np.r_[np.asarray(position,float),q[1:],q[0]].astype(np.float32)[None]
def stage_joints(geo,tilt0,position,q_wxyz,index):
    """Stage joint vector of a measured jug pose: tilt from the jug axis, prismatic offsets from the pose the tilt alone would give."""
    tilt=tilt_deg(q_wxyz);P0,_=jug_pose(geo,np.zeros(3),tilt);out=np.zeros(len(index));d=np.asarray(position,float)-P0
    for i,a in enumerate('xyz'):out[index['joint_'+a]]=d[i]
    out[index['tilt']]=math.radians(tilt-tilt0);return out
def clearance(geo,corners_local,q,tilt,cup_vessel,table):
    """Minimum margins of every jug box corner: above the rim when over the cup, outside the cup wall when below the rim, above the table."""
    P,R=jug_pose(geo,q,tilt);v=P+np.asarray(corners_local,float)@R.T;d=np.linalg.norm(v[:,:2]-geo['cup_position'][:2],axis=1)
    rim=geo['cup_position'][2]+cup_vessel['rim_z_m'];over=d<=CUP_OUTER_RADIUS_M+CLEARANCE_MIN_M;below=v[:,2]<rim
    foot=(np.abs(v[:,:2]-np.asarray(table['center_xy']))<=np.asarray(table['half_xy'])+CLEARANCE_MIN_M).all(1)
    return dict(cup_rim=float(np.where(over,v[:,2]-rim,np.inf).min()),cup_wall=float(np.where(below,d-CUP_OUTER_RADIUS_M,np.inf).min()),table=float(np.where(foot,v[:,2]-table['top_z'],np.inf).min()))
def preflight(geo,corners_local,q,cup_vessel,table):
    """Clearance over the tilt range at above_cup and along the straight move path at the start tilt; None when a margin is below CLEARANCE_MIN_M."""
    tilts=np.r_[np.arange(geo['tilt_zero_deg'],POUR_MAX_TILT_DEG,1.),POUR_MAX_TILT_DEG]
    scan=[clearance(geo,corners_local,q,x,cup_vessel,table) for x in tilts];path=[clearance(geo,corners_local,np.asarray(q)*w,geo['tilt_zero_deg'],cup_vessel,table) for w in np.linspace(0,1,41)]
    worst=lambda rows:{k:min(r[k] for r in rows) for k in rows[0]}
    report=dict(tilt_scan_deg=[float(tilts[0]),float(tilts[-1])],at_above_cup=worst(scan),along_move_path=worst(path),minimum_m=CLEARANCE_MIN_M)
    return None if min(min(report['at_above_cup'].values()),min(report['along_move_path'].values()))<CLEARANCE_MIN_M else report
def solve_above_cup(geo,cup_vessel,corners_local=None,table=None,pour_tilt=POUR_TILT_DEG):
    """Prismatic targets that put the lowest rim vertex over the cup opening at the pour tilt.

    The lip goes on the cup axis, LIP_HEIGHT_ABOVE_RIM_M above the rim, unless the authored jug boxes (handle
    included) would then enter the cup or the table; then the smallest lateral/backward landing offset (<= 3 cm,
    inside the 4.7 cm inner apothem) and, failing that, the smallest extra lip height that clears is used.
    """
    C=geo['cup_position'];h=geo['pour_direction'];lat=geo['tilt_axis']
    shifts=sorted({(round(s*.005,3),round(b*.005,3)) for s in range(-6,7) for b in range(7)},key=lambda x:(abs(x[0])+x[1],abs(x[0]),x[1]))
    for height in [LIP_HEIGHT_ABOVE_RIM_M+.01*i for i in range(5)]:
        for side,back in shifts:
            landing=C+side*lat-back*h+[0.,0.,cup_vessel['rim_z_m']+height]
            P,R=jug_pose(geo,np.zeros(3),pour_tilt);q=landing-lowest_lip(P,quat_wxyz(R))
            report=None if corners_local is None else preflight(geo,corners_local,q,cup_vessel,table)
            if corners_local is not None and report is None:continue
            P,R=jug_pose(geo,q,pour_tilt);lip=lowest_lip(P,quat_wxyz(R));Ps,Rs=jug_pose(geo,q,geo['tilt_zero_deg'])
            return dict(joint_targets_m=q.tolist(),pour_tilt_deg=float(pour_tilt),lip_height_above_rim_m=float(height),
                        landing_offset_m=dict(lateral=float(side),backward=float(back)),landing_point_m=landing.tolist(),
                        lip_at_pour_tilt_m=lip.tolist(),lip_at_start_tilt_m=lowest_lip(Ps,quat_wxyz(Rs)).tolist(),
                        lip_offset_from_cup_axis_m=float(np.linalg.norm(lip[:2]-C[:2])),lip_height_above_rim_check_m=float(lip[2]-C[2]-cup_vessel['rim_z_m']),clearance_m=report)
    raise ValueError('above_cup preflight failed for every landing offset and lip height')

def jug_corners_local(src):
    """Eight corners of every authored Cube under the pitcher (walls, bottom, handle parts), in the pitcher frame."""
    from pxr import UsdGeom
    unit=np.array([[sx,sy,sz,1.] for sx in(-.5,.5) for sy in(-.5,.5) for sz in(-.5,.5)]);out=[]
    for child in src.GetPrimAtPath(PITCHER).GetChildren():
        if child.GetTypeName()=='Cube':
            M=np.array(UsdGeom.Xformable(child).GetLocalTransformation()).T;out.append(((M@unit.T)[:3]).T)
    return np.concatenate(out)


def particle_points(stage):
    from pxr import UsdGeom
    return np.asarray(UsdGeom.Points(stage.GetPrimAtPath(PARTICLES)).GetPointsAttr().Get(),float)


def start_physics_without_warmup(app,ctx,wrappers,api=None,kinematic=False,info=None):
    """Load and start PhysX on the authored stage without advancing it, then initialize the wrappers on one tensor view.

    The start sequence of validate_source_locked_cases_isaac.py in Isaac 6.0.0.1 terms: warm-start callback off, no physics
    in app updates, timeline play -> pause, force_load_physics_from_usd, start_simulation, one numpy simulation view registered
    on SimulationManager (the deprecated prim wrappers ignore the view argument and resolve it through the manager),
    wrapper.initialize(view). No World.reset, no simulate, no default-state teleport. enable_warm_start_callback is the
    deprecated name, kept because enable_default_callbacks(enable_warm_start=False) also drops the stop and stage callbacks
    in 6.0.0.1; enable_post_warm_start_callback is a no-op there and is not called. With kinematic=True the view's
    initialize_kinematic_bodies() runs right after the view exists (omni.physics.tensors: kinematic bodies report transforms
    and velocities only after it); its outcome goes to info['kinematic_bodies_initialized'] and never aborts the start, since
    the tracking check at every sample catches a jug that does not follow its targets.
    """
    if api is None:
        import carb,omni.timeline,omni.physics.core,omni.physics.tensors
        from isaacsim.core.simulation_manager import SimulationManager
        api=dict(settings=carb.settings.get_settings(),timeline=omni.timeline.get_timeline_interface(),
                 physics=omni.physics.core.get_physics_stage_update_interface(),tensors=omni.physics.tensors,manager=SimulationManager)
    manager,timeline,physics=api['manager'],api['timeline'],api['physics']
    manager.enable_warm_start_callback(False)
    api['settings'].set_bool('/app/player/playSimulations',False)
    timeline.set_auto_update(False);timeline.play();app.update();timeline.pause();app.update()
    physics.force_load_physics_from_usd();physics.start_simulation()
    view=api['tensors'].create_simulation_view('numpy',stage_id=ctx.get_stage_id(),backend='physx');view.set_subspace_roots('/')
    if kinematic:
        try:view.initialize_kinematic_bodies();outcome=True
        except Exception as exc:outcome=f'unavailable ({exc!r})'
        if info is not None:info['kinematic_bodies_initialized']=outcome
    manager._physics_sim_view=view;manager._simulation_view_created=True;manager._warmup_needed=False
    for wrapper in wrappers:wrapper.initialize(view)
    if timeline.is_stopped():raise RuntimeError('Contact sensors require a started, paused timeline')
    return view


def initial_state_check(authored_points,points,authored_positions,positions,velocities,tol_m=PRESERVATION_TOL_M,tol_speed=PRESERVATION_TOL_SPEED_M_S):
    """The validator's t=0 assertions as a record: props at the authored pose and at rest, particles at the authored points."""
    points=np.asarray(points,float);authored_points=np.asarray(authored_points,float)
    shift=float(np.linalg.norm(points-authored_points,axis=1).max()) if points.shape==authored_points.shape else math.inf
    position=float(np.abs(np.asarray(positions,float)-np.asarray(authored_positions,float)).max());speed=float(np.abs(np.asarray(velocities,float)).max())
    return dict(initial_state_preserved=bool(shift<=tol_m and position<=tol_m and speed<=tol_speed),max_initial_particle_shift_m=shift,
                particles_equal_authored=bool(points.shape==authored_points.shape and np.array_equal(points,authored_points)),
                max_initial_prop_position_error_m=position,max_initial_prop_speed=speed,tolerances=dict(position_m=tol_m,speed=tol_speed))


def first_sample_kick(authored_points,points,t,steps):
    """Displacement of every particle from the authored lattice at the first recorded sample; what the GPU gate watches."""
    d=np.linalg.norm(np.asarray(points,float)-np.asarray(authored_points,float),axis=1)
    return dict(t=float(t),steps=int(steps),max_shift_m=float(d.max()),p50_shift_m=float(np.median(d)),p99_shift_m=float(np.percentile(d,99)),
                max_speed_m_s=float(d.max()/t),moved_over_5cm=int((d>.05).sum()))


def derive_scene(clip,out,mode=STAGE_MODE):
    """out/initial.usda = the unchanged object fixture as a sublayer + the stage mode's additions; out/scene.json = meta.

    kinematic_targets adds one attribute, physics:kinematicEnabled = 1 on the jug; dynamic_articulation adds /World/PourStage
    and its mount joint. The stage geometry (grip anchor, axes, above_cup solve) is the same in both modes.
    """
    from pxr import Gf,Sdf,Usd,UsdGeom,UsdPhysics
    if mode not in STAGE_MODES:raise ValueError(f'stage mode must be one of {STAGE_MODES}, got {mode!r}')
    dynamic=mode=='dynamic_articulation'
    folder=FIXTURES/str(clip);fixture=folder/'fixture.usda';case=json.loads((folder/'fixture.json').read_text())
    if case['number']!=clip or sha(fixture)!=case['fixture_sha256']:raise ValueError('Fixture changed without a matching manifest')
    src=Usd.Stage.Open(str(fixture));cache=UsdGeom.XformCache()
    def world(path):M=np.array(cache.GetLocalToWorldTransform(src.GetPrimAtPath(path))).T;return M[:3,3],M[:3,:3]
    P0,R0=world(PITCHER);C,_=world(CUP);grip=np.array(UsdGeom.Xformable(src.GetPrimAtPath(PITCHER+'/CoreGrip')).GetLocalTransformation()).T[:3,3]
    if (np.abs(P0-case['initial_pitcher_position']).max()>1e-6 or np.abs(R0-rotation(case['initial_pitcher_quaternion_wxyz'])).max()>1e-6
        or np.abs(C-case['initial_cup_position']).max()>1e-6):raise ValueError('fixture.json poses disagree with fixture.usda')
    q0=quat_wxyz(R0);geo=stage_geometry(P0,q0,C,grip);model=case['water_measurement'];corners=jug_corners_local(src)
    top=np.array(cache.GetLocalToWorldTransform(src.GetPrimAtPath(TABLE_TOP))).T
    table=dict(center_xy=top[:2,3].tolist(),half_xy=(np.abs(np.diag(top[:3,:3]))/2)[:2].tolist(),top_z=float(top[2,3]+abs(top[2,2])/2))
    above=solve_above_cup(geo,model['vessels']['receiving_cup'],corners,table)
    path=out/'initial.usda';stage=Usd.Stage.CreateNew(str(path));stage.GetRootLayer().subLayerPaths=[os.path.relpath(fixture,out)]
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'));UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    Pg=geo['grip_anchor']
    if dynamic:build_articulation(stage,geo,P0,R0,Pg)
    else:
        # Kinematic mount: the only change to the fixture is the jug's kinematic flag. Its pose is commanded at runtime from the
        # stage kinematics recorded in scene.json, so no articulation, joint or drive enters the scene (an over, not a new prim).
        UsdPhysics.RigidBodyAPI(stage.OverridePrim(PITCHER)).CreateKinematicEnabledAttr(True)
    stage.GetRootLayer().Save()
    sample=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==clip)
    if sample['key']!=case['sample']:raise ValueError('motion_player/index.json and fixture.json name different samples')
    user=next(x for x in json.loads((ROOT/'manifests/actionsense.json').read_text())['samples'] if x['sample_id']==CLIPS[clip])
    holding=('declared fixed-joint mount on a joint-driven stage, excluded from the articulation so the jug stays a plain rigid body; not a grasp' if dynamic
             else 'declared kinematic mount: the jug is a kinematic rigid body commanded every physics step to the pose of the joint-driven stage; not a grasp')
    mechanism=(dict(path=STAGE,tilt_limits_deg=[-60.,60.],prismatic_limits_m=[-.6,.6],drives=DRIVES,links_gravity_disabled=True,base_fixed_to_world=True,
                    mount_excluded_from_articulation=MOUNT_EXCLUDED_FROM_ARTICULATION) if dynamic
               else dict(path=None,jug_kinematic_enabled=True,tracking_tolerance_m=KINEMATIC_TRACKING_TOL_M))
    meta=dict(clip=clip,sample=sample,source_sample_id=CLIPS[clip],instruction=user['action'],scope=SCOPE,embodiment=EMBODIMENT,
              source_environment_reconstructed=False,source_motion_replayed=False,holding_constraints=holding,
              fixture=dict(path=str(fixture.relative_to(ROOT)),sha256=case['fixture_sha256'],manifest=str((folder/'fixture.json').relative_to(ROOT)),source_sample=case['sample']),
              scene_sha256=sha(path),source_scene_sublayer=os.path.relpath(fixture,out),
              stage=dict(mode=mode,jug_physics_object=JUG_PHYSICS_OBJECT[mode],command_path=COMMAND_PATH[mode],articulation_in_scene=dynamic,
                         joints=JOINTS,joint_units=['m','m','m','rad'],grip_anchor_world_m=Pg.tolist(),grip_local_m=grip.tolist(),
                         tilt_axis_world=geo['tilt_axis'].tolist(),pour_direction_world=geo['pour_direction'].tolist(),jug_axis_world=geo['jug_axis'].tolist(),
                         tilt_zero_deg=geo['tilt_zero_deg'],**mechanism),
              initial_pitcher_position_m=P0.tolist(),initial_pitcher_quaternion_wxyz=q0.tolist(),initial_cup_position_m=C.tolist(),cup_table=table,
              targets=dict(move=MOVE_TARGETS,tilt=TILT_TARGETS,fill=FILL_TARGETS),above_cup=above,
              static_spill_angle_deg=static_spill_angle_deg(model['initial_amount_ml'],model['vessels']['pitcher']),
              water_measurement=model,measurement_model=str((folder/'fixture.json').relative_to(ROOT))+'#water_measurement',
              physics_dt_s=DT,sample_period_s=DT*SAMPLE_EVERY,persona=dict(source=PERSONA_SOURCE,version=PERSONA_VERSION,bands_ml=BANDS,instructions=INSTRUCTION),
              released_user_information=released_user_information(user),assumptions=ASSUMPTIONS)
    write_json(out/'scene.json',meta)
    return path,meta


def build_articulation(stage,geo,P0,R0,Pg):
    """dynamic_articulation: /World/PourStage = fixed base, three prismatic links, a revolute carrier and the fixed-joint mount to the jug."""
    from pxr import Gf,Sdf,UsdGeom,UsdPhysics
    UsdGeom.Xform.Define(stage,STAGE)
    def link(name,mass,visual=None):
        prim=UsdGeom.Xform.Define(stage,f'{STAGE}/{name}');x=UsdGeom.Xformable(prim);x.AddTranslateOp().Set(Gf.Vec3d(*map(float,Pg)));x.AddOrientOp().Set(Gf.Quatf(1.))
        p=prim.GetPrim();UsdPhysics.RigidBodyAPI.Apply(p);m=UsdPhysics.MassAPI.Apply(p);m.CreateMassAttr(float(mass));m.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-3,1e-3,1e-3))
        p.CreateAttribute('physxRigidBody:disableGravity',Sdf.ValueTypeNames.Bool).Set(True);p.AddAppliedSchema('PhysxRigidBodyAPI')
        if visual:  # display geometry only: no CollisionAPI, so it is not a PhysX shape
            offset,size,color=visual;cube=UsdGeom.Cube.Define(stage,f'{STAGE}/{name}/visual');cube.CreateSizeAttr(1.)
            cube.AddTranslateOp().Set(Gf.Vec3d(*offset));cube.AddScaleOp().Set(Gf.Vec3f(*size));cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        return f'{STAGE}/{name}'
    def drive(joint,kind):
        d=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),kind);k,c,f=DRIVES[kind];d.CreateTypeAttr('force');d.CreateStiffnessAttr(k);d.CreateDampingAttr(c);d.CreateMaxForceAttr(f)
    base=link('base',1.,((0.,0.,.2),(.02,.02,.4),(.2,.25,.31)))
    anchor=UsdPhysics.FixedJoint.Define(stage,f'{STAGE}/anchor');anchor.CreateBody1Rel().SetTargets([base]);anchor.CreateLocalPos0Attr(Gf.Vec3f(*map(float,Pg)))
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    prev=base
    for axis in 'XYZ':
        current=link('link_'+axis.lower(),.2);j=UsdPhysics.PrismaticJoint.Define(stage,f'{STAGE}/joint_{axis.lower()}')
        j.CreateBody0Rel().SetTargets([prev]);j.CreateBody1Rel().SetTargets([current]);j.CreateAxisAttr(axis);j.CreateLowerLimitAttr(-.6);j.CreateUpperLimitAttr(.6);drive(j,'linear');prev=current
    carrier=link('carrier',.2,((0.,0.,0.),(.03,.03,.03),(.5,.52,.55)))
    fq=quat_wxyz(geo['joint_frame']);frame=Gf.Quatf(float(fq[0]),Gf.Vec3f(*map(float,fq[1:])))
    j=UsdPhysics.RevoluteJoint.Define(stage,f'{STAGE}/tilt');j.CreateBody0Rel().SetTargets([prev]);j.CreateBody1Rel().SetTargets([carrier]);j.CreateAxisAttr('X')
    j.CreateLocalRot0Attr(frame);j.CreateLocalRot1Attr(frame);j.CreateLowerLimitAttr(-60.);j.CreateUpperLimitAttr(60.);drive(j,'angular')
    # The carrier holds the recorded jug through a declared fixed joint: a mount, not a grasp. Jug pose stays as recorded. The joint is
    # excluded from the articulation (a PhysX fixed joint between the carrier link and the jug body), so the jug keeps the fixture's
    # rigid-body particle coupling instead of becoming an articulation link; see MOUNT_EXCLUDED_FROM_ARTICULATION.
    local1=R0.T@(Pg-P0);rot1=quat_wxyz(R0.T);mount=UsdPhysics.FixedJoint.Define(stage,f'{STAGE}/mount')
    mount.CreateBody0Rel().SetTargets([carrier]);mount.CreateBody1Rel().SetTargets([PITCHER]);mount.CreateLocalPos1Attr(Gf.Vec3f(*map(float,local1)))
    mount.CreateLocalRot1Attr(Gf.Quatf(float(rot1[0]),Gf.Vec3f(*map(float,rot1[1:]))));mount.CreateExcludeFromArticulationAttr(MOUNT_EXCLUDED_FROM_ARTICULATION)


class PourEnvironment:
    def __init__(self,args,out,meta,stage,world,robot,vessels,sim,authored_points=None,jug=None):
        self.args,self.out,self.meta,self.stage,self.world,self.robot,self.vessels,self.sim=args,out,meta,stage,world,robot,vessels,sim
        self.dt=DT;self.t=0.;self.n=0;self.frames=[];self.trace=[];self.events=[];self._arrays=None
        self.authored_points=authored_points;self.first_sample_kick=None
        self.mode=meta['stage']['mode'];self.kinematic=self.mode=='kinematic_targets';self.jug=jug;self.jug_indices=np.array([0],np.uint32)
        if self.kinematic and jug is None:raise RuntimeError('kinematic_targets mode needs the kinematic jug view')
        if not self.kinematic and robot is None:raise RuntimeError('dynamic_articulation mode needs the stage articulation')
        self.names=list(JOINTS) if self.kinematic else list(robot.dof_names);self.index={n:i for i,n in enumerate(self.names)}
        missing=[j for j in JOINTS if j not in self.index]
        if missing:raise RuntimeError(f'Stage articulation lacks joints {missing}; found {self.names}')
        self.command=np.zeros(len(self.names));self.model=meta['water_measurement'];self.tilt0=meta['stage']['tilt_zero_deg']
        self.geo=stage_geometry(meta['initial_pitcher_position_m'],meta['initial_pitcher_quaternion_wxyz'],meta['initial_cup_position_m'],meta['stage']['grip_local_m'])
        self.commanded_pose=stage_pose(self.geo,self.tilt0,self.command,self.index)  # the authored jug pose at the zero joint vector
        self.max_jug_pose_error_m=0.;self.max_jug_orientation_error_deg=0.
        self.binding=json.loads((ROOT/f'motion_player/task_models/clips/{args.clip}/criteria_binding.json').read_text());self.config=bound_water_config(self.binding)
        self.hold_s=self.config['time_window_rules']['hold_s']
        self.pause_s=0.;self.still_run_s=0.;self.last_joints=None;self.first_pour_command_time=None;self.first_outflow_time=None;self.pour_tilt_deg=POUR_TILT_DEG
        self.initial=None;self.initial_index=0;self.episode_start_t=0.
        self.skills={'move':'Translate the mounted jug to a named pose (above_cup | start) at its current tilt; nominal 2 s / speed_scale.',
                     'tilt':'Rotate the jug about the grip axis to a named tilt angle (tilt_060 ... tilt_090) in 1.5 s / speed_scale; no translation. Targets of 70 deg or more count as the first pour command.',
                     'pour':'Tilt to the pour angle (80 deg, or the current tilt if higher; the last escalated pour angle, reported as pour_tilt_deg_used, persists for later pours), hold while the measured cup volume plus a lookahead (0.5 s of inflow, at most 10 mL) is below the named fill target; whenever the volume projected at the measured inflow for the rest of the dwell would end more than 10 mL short, raise the tilt 2.5 deg in a 0.25 s sub-ramp (at most every 0.75 s, up to 90 deg, only while at least 0.25 s of dwell remain), and at 90 deg an inflow below 1 mL/s ends the dwell; then return to 60 deg. The dwell never exceeds duration_s; status incomplete if the cup ended more than 10 mL below the target.',
                     'hold':'Hold the current joint drive targets for duration_s; physics continues.',
                     'observe':'One fresh 0.05 s measured sample.',
                     'done':'Settle 1.5 s and stop; the independent checker decides.'}
        self.targets=[*MOVE_TARGETS,*TILT_TARGETS,*FILL_TARGETS]
        self.valid_pairs={'move':list(MOVE_TARGETS),'tilt':list(TILT_TARGETS),'pour':list(FILL_TARGETS),'hold':['none'],'observe':['none'],'done':['none']}
    # ---- measurement ----
    def particles(self):return particle_points(self.stage)
    def sample(self,label):
        pts=self.particles();p,q=(np.asarray(x,float) for x in self.vessels.get_world_poses());v=np.asarray(self.vessels.get_velocities(),float)
        if not self.frames and self.authored_points is not None and len(pts)==len(self.authored_points):self.first_sample_kick=first_sample_kick(self.authored_points,pts,self.t,self.n)
        contact=np.linalg.norm(np.asarray(self.vessels.get_contact_force_matrix(dt=self.dt),float),axis=-1);joints=self.joints_of(p[0],q[0])
        if not np.isfinite(np.r_[pts.ravel(),p.ravel(),q.ravel(),v.ravel(),contact.ravel(),joints]).all():raise RuntimeError('Nonfinite measured state')
        if len(pts)!=self.model['particle_count']:raise RuntimeError('Particle count changed; volume balance is not observable')
        try:
            quant=quantities(pts,{'pitcher':(p[0],q[0]),'receiving_cup':(p[1],q[1])},self.model)
            water=dict(cup_ml=quant['receiving_cup'],pitcher_ml=quant['pitcher'],outside_ml=quant['spill_volume']);invalid=None
        except ValueError as exc:water=None;invalid=str(exc)
        lip=lowest_lip(p[0],q[0]);rim=p[1][2]+self.model['vessels']['receiving_cup']['rim_z_m']
        # Physics health: the measured jug pose against the pose the latest joint command asks for (kinematic: float32 readback
        # noise; dynamic: the drive's tracking lag). The maxima go to result.json.
        Pc,qc=self.commanded_pose;pose_error=float(np.linalg.norm(p[0]-Pc));orientation_error=rotation_error_deg(q[0],qc)
        self.max_jug_pose_error_m=max(self.max_jug_pose_error_m,pose_error);self.max_jug_orientation_error_deg=max(self.max_jug_orientation_error_deg,orientation_error)
        f=dict(t=self.t,label=label,water=water,measurement_invalid_reason=invalid,
               pitcher=dict(position_m=p[0].tolist(),quaternion_wxyz=q[0].tolist(),tilt_deg=tilt_deg(q[0]),lip_point_m=lip.tolist(),
                            lip_offset_from_cup_axis_m=float(np.linalg.norm(lip[:2]-p[1][:2])),lip_height_above_cup_rim_m=float(lip[2]-rim),
                            linear_speed_m_s=float(np.linalg.norm(v[0,:3])),angular_speed_rad_s=float(np.linalg.norm(v[0,3:6])),
                            commanded_position_m=Pc.tolist(),commanded_quaternion_wxyz=qc.tolist(),pose_error_m=pose_error,orientation_error_deg=orientation_error),
               cup=dict(position_m=p[1].tolist(),tilt_deg=tilt_deg(q[1]),speed_m_s=float(np.linalg.norm(v[1,:3])),pitcher_contact_N=float(contact.max())),
               stage_joint_positions=joints.tolist(),stage_joint_targets=self.command.tolist())
        if water and self.initial is not None and self.first_outflow_time is None and water['pitcher_ml']<=self.initial['water']['pitcher_ml']-1.:self.first_outflow_time=self.t
        self.frames.append(f);self._arrays=None
        self.trace.append(dict(t=self.t,label=label,particle_positions=pts.astype(np.float32),pitcher_position=p[0].copy(),pitcher_quaternion_wxyz=q[0].copy(),
                               cup_position=p[1].copy(),cup_quaternion_wxyz=q[1].copy(),cup_linear_velocity=v[1,:3].copy()))
        if self.kinematic and pose_error>KINEMATIC_TRACKING_TOL_M:  # recorded first, then refused: a kinematic body is where its target says
            raise RuntimeError(f'Kinematic jug does not follow its targets: {pose_error:.3e} m from the commanded pose at t={self.t:.3f} s (tolerance {KINEMATIC_TRACKING_TOL_M})')
        return f
    def joints_of(self,position,q_wxyz):
        """Measured stage joints: the articulation's own in dynamic mode, the joint vector of the measured jug pose in kinematic mode."""
        if self.kinematic:return stage_joints(self.geo,self.tilt0,position,q_wxyz,self.index)
        return np.asarray(self.robot.get_joint_positions()[0],float)
    def measured_joints(self):
        if not self.kinematic:return np.asarray(self.robot.get_joint_positions()[0],float)
        p,q=(np.asarray(x,float) for x in self.vessels.get_world_poses());return self.joints_of(p[0],q[0])
    def water(self):
        for f in reversed(self.frames):
            if f['water'] is not None:return f['water']
        raise RuntimeError('No valid water measurement')
    def inflow_rate(self,window=LOOKAHEAD_S):
        now=then=None
        for f in reversed(self.frames):
            if f['water'] is None:continue
            if now is None:now=f;continue
            then=f
            if f['t']<=now['t']-window+1e-9:break
        if now is None or then is None:return 0.
        return float((now['water']['cup_ml']-then['water']['cup_ml'])/max(now['t']-then['t'],self.dt))
    def ready(self,f):
        w=f['water'];eps=self.model['particle_volume_ml']+1e-8  # the scorer's own initial-state gate
        return w is not None and abs(w['pitcher_ml']-self.model['initial_amount_ml'])<=eps and w['cup_ml']<=eps and w['outside_ml']<=eps
    # ---- actuation ----
    def _account_pause(self,measured,label):
        if self.last_joints is not None:
            d=np.abs(measured-self.last_joints)/self.dt
            still=max(d[self.index['joint_'+a]] for a in 'xyz')<STILL_LINEAR_M_S and d[self.index['tilt']]<STILL_ANGULAR_RAD_S
        else:still=False
        if label=='policy:hold' and self.first_pour_command_time is None and still:
            self.still_run_s+=self.dt;self.pause_s=max(self.pause_s,self.still_run_s)
        else:self.still_run_s=0.
        self.last_joints=np.asarray(measured,float).copy()
    def step(self,q,label):
        # One physics step under one joint command. kinematic_targets: the command becomes the jug pose through the stage kinematics
        # and is written as this step's kinematic target (validator style: target, simulate, fetch); the pause accounting then uses
        # the commanded joint velocities. dynamic_articulation: joint drive targets, measured joints for the pause accounting.
        q=np.asarray(q,float);self.commanded_pose=stage_pose(self.geo,self.tilt0,q,self.index)
        if self.kinematic:self.jug._physics_view.set_kinematic_targets(kinematic_target(*self.commanded_pose),self.jug_indices)
        else:self.robot.set_joint_position_targets(np.asarray([q],np.float32))
        self.sim.simulate(self.dt,self.t);self.sim.fetch_results();self.t+=self.dt;self.n+=1
        self._account_pause(q if self.kinematic else np.asarray(self.robot.get_joint_positions()[0],float),label)
        if self.n%SAMPLE_EVERY==0:self.sample(label)
    def hold(self,duration,label):
        for _ in range(max(1,round(duration/self.dt))):self.step(self.command,label)
    def q_with(self,xyz=None,tilt=None):
        q=self.command.copy()
        if xyz is not None:
            for axis,value in zip('xyz',xyz):q[self.index['joint_'+axis]]=float(value)
        if tilt is not None:q[self.index['tilt']]=math.radians(tilt-self.tilt0)
        return q
    def move_joints(self,target,seconds,label):
        start=self.command.copy();target=np.asarray(target,float);steps=max(1,round(seconds/self.dt))
        for i in range(steps):
            w=min(1.,(i+1)/steps);w=w*w*(3-2*w);self.step(start*(1-w)+target*w,label)
        self.command=target.copy();measured=self.measured_joints()
        return dict(prismatic_error_m=float(max(abs(measured[self.index['joint_'+a]]-target[self.index['joint_'+a]]) for a in 'xyz')),
                    tilt_error_deg=float(math.degrees(abs(measured[self.index['tilt']]-target[self.index['tilt']]))))
    def settle_and_gate(self,settle_s,max_s):
        # Readiness is the scorer's own initial-state gate. It is checked on the settled frame first; if a few particles
        # left the jug while settling (they are counted as spill from then on), the authored first sample is used as the
        # scored initial state instead, as the source-locked replays do. Pause accounting starts after the settle either way.
        self.hold(settle_s,'initial_settle')
        while not self.ready(self.frames[-1]) and self.t<max_s-1e-9:self.hold(min(.5,max_s-self.t),'initial_settle')
        f=self.frames[-1]
        if self.ready(f):index=len(self.frames)-1;source='settled'
        elif self.ready(self.frames[0]):index=0;source='authored_first_sample'
        else:raise RuntimeError(f'invalid episode: initial water state not ready after {self.t:.2f} s settle: {f["water"]} {f["measurement_invalid_reason"] or ""}')
        self.initial=copy.deepcopy(self.frames[index]);self.initial_index=index;self.initial_state_source=source;self.settled_water=f['water']
        self.episode_start_t=self.t;self.pause_s=0.;self.still_run_s=0.
        return self.frames[index]
    # ---- planner interface ----
    def persona(self):
        lo,hi=BANDS[self.args.persona]
        return dict(id=self.args.persona,source=PERSONA_SOURCE,version=PERSONA_VERSION,instruction=INSTRUCTION[self.args.persona],
                    qualifying_pre_pour_pause_s=self.pause_s,first_pour_command_time_s=self.first_pour_command_time,fill_band_ml=[lo,hi])
    def observe(self):
        f=self.frames[-1];w=self.water();initial=self.initial['water'] if self.initial else w;cup=self.model['vessels']['receiving_cup']
        decisions=len(self.planner.decisions) if hasattr(self,'planner') else 0;gained=w['cup_ml']-initial['cup_ml'];lost=initial['pitcher_ml']-w['pitcher_ml']
        return dict(time_s=self.t,clip_id=self.args.clip,task='pour_water',scope=SCOPE,embodiment=EMBODIMENT,
                    episode_sim_budget_s=EPISODE_S,remaining_sim_seconds=max(0.,EPISODE_S-(self.t-self.episode_start_t)),
                    remaining_model_decisions=self.args.max_decisions-decisions,remaining_actions=MAX_ACTIONS-len(self.events),
                    primitive_nominal_cost_seconds=dict(move=MOVE_S,tilt=TILT_S,pour=f'{POUR_RAMP_S} + dwell (<= duration_s) + {POUR_RETURN_S}',hold='duration_s',observe=OBSERVE_S,done=DONE_SETTLE_S),
                    motion_speed_contract='Motion time equals nominal cost / speed_scale; hold uses duration_s; the pour dwell is capped by duration_s.',
                    water=dict(cup_ml=w['cup_ml'],pitcher_ml=w['pitcher_ml'],outside_ml=w['outside_ml'],total_ml=self.model['particle_count']*self.model['particle_volume_ml'],
                               particle_count=self.model['particle_count'],initial=initial,gained_ml=gained,lost_ml=lost,
                               balance_error_ml=abs(lost-gained-(w['outside_ml']-initial['outside_ml'])),inflow_rate_ml_s=self.inflow_rate(),
                               first_outflow_time_s=self.first_outflow_time,measurement_valid=f['water'] is not None,outside_includes_airborne_water=True),
                    pitcher={**f['pitcher'],'stage_joint_positions':dict(zip(self.names,f['stage_joint_positions'])),'stage_joint_targets':dict(zip(self.names,self.command.tolist()))},
                    cup={**f['cup'],'rim_z_m':cup['rim_z_m'],'inner_apothem_m':cup['inner_apothem_m']},
                    targets=dict(move=MOVE_TARGETS,tilt=TILT_TARGETS,fill=FILL_TARGETS),valid_skill_target_pairs=self.valid_pairs,
                    task_checker=self.interim_check(),persona=self.persona(),
                    released_user_information=self.meta.get('released_user_information',{}),limitations=self.meta['assumptions'])
    def execute(self,a):
        skill=a.get('skill');target=a.get('target') or 'none';speed=min(1.5,max(.5,float(a.get('speed_scale',1.))));duration=float(a.get('duration_s',1.))
        if skill not in self.skills:return dict(status='failed',reason='Unknown skill')
        if target not in self.valid_pairs[skill]:
            return dict(status='failed',reason=f'{skill} accepts targets {self.valid_pairs[skill]}; got {target}',feedback='No motion executed; choose a valid skill/target pair.')
        if skill in ('hold','observe','done'):
            self.hold(duration if skill=='hold' else OBSERVE_S if skill=='observe' else DONE_SETTLE_S,'policy:'+skill)
            r=dict(status='success',qualifying_pre_pour_pause_s=self.pause_s,water=self.water())
            if skill=='done':r.update(finished=True,task_checker=self.interim_check())
            return r
        if skill=='move':
            xyz=self.meta['above_cup']['joint_targets_m'] if target=='above_cup' else [0.,0.,0.]
            err=self.move_joints(self.q_with(xyz=xyz),MOVE_S/speed,'policy:move_'+target);f=self.frames[-1]['pitcher']
            return dict(status='success' if err['prismatic_error_m']<.005 else 'failed',**err,lip_offset_from_cup_axis_m=f['lip_offset_from_cup_axis_m'],
                        lip_height_above_cup_rim_m=f['lip_height_above_cup_rim_m'],water=self.water())
        if skill=='tilt':
            deg=TILT_TARGETS[target]
            if deg>=POUR_COMMAND_TILT_DEG and self.first_pour_command_time is None:self.first_pour_command_time=self.t
            err=self.move_joints(self.q_with(tilt=deg),TILT_S/speed,'policy:tilt_'+target);measured=self.frames[-1]['pitcher']['tilt_deg']
            return dict(status='success' if abs(measured-deg)<1.5 else 'failed',target_tilt_deg=deg,measured_tilt_deg=measured,**err,water=self.water())
        return self.pour(FILL_TARGETS[target],speed,duration,target)
    def pour(self,target_ml,speed,dwell_cap,name):
        if self.first_pour_command_time is None:self.first_pour_command_time=self.t
        measured=self.frames[-1]['pitcher']['tilt_deg'];angle=min(POUR_MAX_TILT_DEG,max(POUR_TILT_DEG,self.pour_tilt_deg,measured if measured>=75. else 0.))
        self.move_joints(self.q_with(tilt=angle),POUR_RAMP_S/speed,f'policy:pour_ramp_{name}');ramp_tilt=self.frames[-1]['pitcher']['tilt_deg']
        start=self.t;last_escalation=start;stalled_at_max=False;escalations=0
        while self.t-start<dwell_cap-1e-9:
            water=self.water();rate=max(self.inflow_rate(),0.)
            if water['cup_ml']+min(rate*LOOKAHEAD_S,FILL_TOLERANCE_ML)>=target_ml:break  # stop implies reached
            # The recorded clip-120 pour drained the jug 161.7 -> 111.4 mL at a steady 80-82 deg while its outflow fell 31.8 -> 5.3 mL/s,
            # so a low-rate stall test never fires inside one dwell; escalate as soon as the fill projected at the current rate is short.
            remaining=dwell_cap-(self.t-start);short=water['cup_ml']+rate*remaining<target_ml-FILL_TOLERANCE_ML
            if short and self.t-last_escalation>=ESCALATION_EVERY_S-1e-9:
                if angle>=POUR_MAX_TILT_DEG-1e-9:
                    if rate<STALL_RATE_ML_S:stalled_at_max=True;break
                elif remaining>=ESCALATION_RAMP_S-1e-9:  # a sub-ramp never runs past the cap, so the dwell ends at duration_s exactly
                    angle=min(POUR_MAX_TILT_DEG,angle+ESCALATION_DEG);last_escalation=self.t;escalations+=1
                    self.move_joints(self.q_with(tilt=angle),ESCALATION_RAMP_S,f'policy:pour_dwell_{name}');continue
            for _ in range(SAMPLE_EVERY):self.step(self.command,f'policy:pour_dwell_{name}')
        dwell=self.t-start;dwell_end_tilt=self.frames[-1]['pitcher']['tilt_deg'];self.move_joints(self.q_with(tilt=RETURN_TILT_DEG),POUR_RETURN_S/speed,f'policy:pour_return_{name}')
        self.pour_tilt_deg=angle;water=self.water();reached=water['cup_ml']>=target_ml-FILL_TOLERANCE_ML
        return dict(status='success' if reached else 'incomplete',target_ml=target_ml,cup_ml=water['cup_ml'],reached=bool(reached),pour_tilt_deg_used=angle,dwell_s=dwell,escalations=escalations,
                    measured_tilt_deg_after_ramp=ramp_tilt,measured_tilt_deg_at_dwell_end=dwell_end_tilt,measured_tilt_deg=self.frames[-1]['pitcher']['tilt_deg'],
                    overshoot_ml=max(0.,water['cup_ml']-target_ml),flow_stalled_at_max_tilt=stalled_at_max,water=water,
                    feedback=None if reached else 'Target not reached within duration_s; pour again or choose another target.')
    def record(self,events):
        self.events=events;write_json(self.out/'autonomous_events.json',events)
    # ---- scoring ----
    def checker_frame(self,f):
        w=f['water'];values=dict(cup_volume=(w['cup_ml'],'ml','receiving_cup'),pitcher_volume=(w['pitcher_ml'],'ml','pitcher'),
                                 spill_volume=(w['outside_ml'],'ml','water_inventory'),cup_speed=(f['cup']['speed_m_s'],'m/s','receiving_cup'))
        return dict(t=f['t'],measurements={k:dict(value=v,unit=u,entity_id=e,valid=True,source='simulator_state') for k,(v,u,e) in values.items()})
    def final_window(self):
        return self.frames[window_start([f['t'] for f in self.frames],self.initial_index,self.hold_s):]
    def interim_check(self):
        """Upstream rules on the cached per-sample volumes; the authoritative score() re-reads the particle trace at the end."""
        if self.initial is None:return dict(task_outcome='NOT_EVALUABLE',outcome='NOT_EVALUABLE',failed_checks=[],error='no settled initial state yet')
        invalid=[f['t'] for f in self.frames[self.initial_index:] if f['water'] is None]
        if invalid:return dict(task_outcome='NOT_EVALUABLE',outcome='NOT_EVALUABLE',failed_checks=[],error=f'{len(invalid)} invalid vessel measurements since t={invalid[0]:.2f} s')
        data=dict(schema_version='1.0',sample=self.config['sample'],provenance=dict(kind='robot_execution',run_id='pour-water-object-telemetry',producer='isaac_pbd_volume_adapter',clock='measured'),
                  initial=self.checker_frame(self.initial),final_window=[self.checker_frame(f) for f in self.final_window()])
        try:r=upstream_check(self.config,data,'robot_execution')
        except ValueError as exc:r=dict(task_outcome='NOT_EVALUABLE',error=str(exc))
        return dict(outcome=r['task_outcome'],failed_checks=r.get('failed_checks',[]),**{k:v for k,v in r.items() if k!='failed_checks'})
    def persona_check(self,task_outcome):
        lo,hi=BANDS[self.args.persona];rows=self.final_window();cups=[f['water']['cup_ml'] for f in rows if f['water'] is not None]
        band=bool(cups) and len(cups)==len(rows) and all(lo<=c and (hi is None or c<=hi) for c in cups)
        pause=self.pause_s>=2.-1e-6 if self.args.persona=='A' else self.pause_s<=.25
        poured=self.first_pour_command_time is not None;constraint=bool(poured and pause and band)
        return dict(outcome='PASS' if task_outcome=='PASS' and constraint else 'FAIL',persona_constraint_satisfied=constraint,pass_pause=bool(pause),pass_band=bool(band),
                    pour_commanded=poured,pause_s=self.pause_s,first_pour_command_time_s=self.first_pour_command_time,
                    final_window_cup_ml_range=[min(cups),max(cups)] if cups else None,final_window_frames=len(rows),band_ml=[lo,hi],source=PERSONA_SOURCE,version=PERSONA_VERSION,
                    pause_rule=('commanded' if self.kinematic else 'measured')+' stage joint velocities below 0.001 m/s and 0.01 rad/s during hold actions before the first tilt (>= 70 deg) or pour command; consecutive holds merge; A >= 2.0 s, B <= 0.25 s',
                    band_rule='every completion-window frame (last 0.5 s plus one earlier frame) inside the band')
    def trace_arrays(self):
        if self._arrays is None:
            x=self.trace;self._arrays=dict(time=np.array([r['t'] for r in x]),particle_ids=np.arange(self.model['particle_count']),
                particle_positions=np.stack([r['particle_positions'] for r in x]),pitcher_position=np.array([r['pitcher_position'] for r in x]),
                pitcher_quaternion_wxyz=np.array([r['pitcher_quaternion_wxyz'] for r in x]),cup_position=np.array([r['cup_position'] for r in x]),
                cup_quaternion_wxyz=np.array([r['cup_quaternion_wxyz'] for r in x]),cup_linear_velocity=np.array([r['cup_linear_velocity'] for r in x]))
        return self._arrays
    def evaluate(self):
        result=score(self.trace_arrays(),self.config,self.model,'robot_execution',self.initial_index)
        task={**result,'outcome':result.get('task_outcome'),'failed_checks':result.get('failed_checks',[])};persona=self.persona_check(task['outcome'])
        valid=[f for f in self.frames if f['water'] is not None]
        return dict(task=task,persona=persona,persona_constraint_satisfied=persona['persona_constraint_satisfied'],personalized_goal_state_task_success=persona['outcome']=='PASS',
                    measurement_model=self.meta['measurement_model'],initial_index=self.initial_index,initial_settle_s=self.episode_start_t,
                    qualifying_pre_pour_pause_s=self.pause_s,first_pour_command_time_s=self.first_pour_command_time,first_outflow_time_s=self.first_outflow_time,
                    pour_tilt_deg_used=self.pour_tilt_deg,final_water_ml=self.water(),max_outside_ml=max(f['water']['outside_ml'] for f in valid),
                    peak_pitcher_cup_contact_N=max(f['cup']['pitcher_contact_N'] for f in self.frames),max_cup_speed_m_s=max(f['cup']['speed_m_s'] for f in self.frames),
                    invalid_measurement_frames=len(self.frames)-len(valid),stage_joint_names=self.names,stage_mode=self.mode,jug_command_path=COMMAND_PATH[self.mode],
                    max_jug_pose_error_m=self.max_jug_pose_error_m,max_jug_orientation_error_deg=self.max_jug_orientation_error_deg)


def action(skill,target='none',duration=1.,speed=1.):
    return dict(skill=skill,object='pitcher' if skill in('move','tilt','pour') else 'none',target=target,speed_scale=speed,grip_scale=1.,duration_s=duration)
def control_script(mode,persona,hold_s):
    """Frozen scripted controls as (action, attempts): reference A/B, the wrong-persona flip, no-action and wrong-action."""
    reference={'A':[(action('hold',duration=2.1),1),(action('move','above_cup',2.),1),(action('pour','cup_110ml',5.),3),(action('observe',duration=OBSERVE_S),1),(action('done',duration=DONE_SETTLE_S),1)],
               'B':[(action('move','above_cup',2.),1),(action('pour','cup_170ml',5.),3),(action('observe',duration=OBSERVE_S),1),(action('done',duration=DONE_SETTLE_S),1)]}
    if mode=='reference':return reference[persona]
    if mode=='wrong-persona':return reference['B' if persona=='A' else 'A']
    if mode=='no-action':return [(action('hold',duration=hold_s),1),(action('done',duration=DONE_SETTLE_S),1)]
    if mode=='wrong-action':return [(action('pour','cup_170ml',5.),1),(action('done',duration=DONE_SETTLE_S),1)]
    raise ValueError('Unknown control mode')
def run_script(env,script):
    events=[]
    for act,attempts in script:
        for attempt in range(attempts):
            start=env.t;result=env.execute(act)
            events.append(dict(index=len(events),attempt=attempt+1,start_s=start,end_s=env.t,action=act,result=result));env.record(events)
            print('POUR_ACTION',json.dumps(dict(action=act,result={k:v for k,v in result.items() if k!='water'}),default=str),flush=True)
            if result['status']!='incomplete':break
    return events
def build_task(clip,env,meta):
    user=next(s for s in json.loads((ROOT/'manifests/actionsense.json').read_text())['samples'] if s['sample_id']==CLIPS[clip])
    checker=json.loads((ROOT/'success_check/configs/task_group_configs/actionsense/pour_water.json').read_text())
    return dict(key=task_key(clip),clip_id=clip,instruction=user['action'],scope=SCOPE,robot_embodiment=EMBODIMENT,
                source_user_id=user['user_id'],source_explicit_persona=user.get('explicit_persona',{}),source_persona_evidence=user.get('persona_evidence',{}),
                source_user_information_role='Released subject-mapped metadata included as conditioning input; do not invent behavioral constraints from body measures/expertise. Designed A/B preferences below are separate from measured source persona.',
                persona=env.persona(),skills=env.skills,targets=dict(move=MOVE_TARGETS,tilt=TILT_TARGETS,fill=FILL_TARGETS),valid_skill_target_pairs=env.valid_pairs,
                skill_contract='The jug starts mounted and filled (210 mL) beside the glass. move above_cup places the lowest lip over the glass axis 4 cm above its rim at the 80 deg pour tilt; pour fills the glass toward the named target with closed-loop stopping on the measured cup volume; tilt sets a named angle without translation; hold before the first tilt or pour implements the persona pause; observe returns fresh measurements; done settles 1.5 s and ends the episode. Water outside both vessels, including airborne water, counts as spill in the independent checker, so finish with the jug returned toward upright and the water settled.',
                success_criteria=dict(checker=checker,bound_owners=env.config['target_rules'],time_window_rules=env.config['time_window_rules'],task_rules=env.config['task_rules'],measurement_model=meta['measurement_model']),
                model_controls='Only returned actions are executed, with no scripted fallback.')


class Terminated(RuntimeError):
    """Raised once by the SIGTERM handler so that the finally block of main() still scores and writes the trial."""
def terminate(signum,frame):
    signal.signal(signum,signal.SIG_IGN)  # a second signal must not interrupt the evidence writes
    raise Terminated(f'terminated by signal {signum} ({signal.Signals(signum).name}); terminal state scored')


def parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--clip',type=int,choices=sorted(CLIPS),required=True)
    p.add_argument('--mode',choices=['reference','no-action','wrong-action','wrong-persona','astra'],required=True)
    p.add_argument('--persona',choices=['A','B'],default='A');p.add_argument('--planner-spool',type=Path,help='AutonomousPlanner spool (astra mode)')
    p.add_argument('--max-decisions',type=int,default=DEFAULT_MAX_DECISIONS,help='Astra decision budget; must not exceed the broker --max-requests (20)')
    p.add_argument('--control-hold-s',type=float,default=10.,help='no-action hold in s (longer than the 8 s source clips)')
    p.add_argument('--settle-s',type=float,default=1.,help='initial settle before the readiness gate');p.add_argument('--settle-max-s',type=float,default=4.,help='settling is extended in 0.5 s steps up to this limit while the gate fails')
    p.add_argument('--stage-mode',choices=list(STAGE_MODES),default=STAGE_MODE,help='kinematic_targets (default): kinematic jug commanded every step to the stage pose of the joint targets; dynamic_articulation: driven /World/PourStage with a fixed-joint mount to the dynamic jug')
    p.add_argument('--derive-only',action='store_true',help='write initial.usda and scene.json on CPU (pxr only) and exit')
    p.add_argument('--out',type=Path,required=True)
    return p


def main():
    p=parser();a=p.parse_args()
    for name in ['control_hold_s','settle_s','settle_max_s']:
        if not math.isfinite(getattr(a,name)) or getattr(a,name)<=0:p.error(f'--{name.replace("_","-")} must be finite and positive')
    if a.settle_max_s<a.settle_s:p.error('--settle-max-s must be at least --settle-s')
    if a.mode=='astra' and a.planner_spool is None:p.error('--planner-spool is required for --mode astra')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    kinematic=a.stage_mode=='kinematic_targets'
    if a.derive_only:
        path,meta=derive_scene(a.clip,out,a.stage_mode)
        print(json.dumps(dict(initial_usda=str(path),scene_sha256=meta['scene_sha256'],stage=meta['stage'],above_cup=meta['above_cup'],static_spill_angle_deg=meta['static_spill_angle_deg']),indent=2));return 0
    report=dict(status='ERROR',parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},scope=SCOPE,embodiment=EMBODIMENT,
                runtime=dict(host=platform.node(),physics_hz=round(1/DT),isaac_gpu_index=os.environ.get('ISAAC_GPU_INDEX','0')),
                stage_mode=a.stage_mode,jug_command_path=COMMAND_PATH[a.stage_mode],
                # kinematic_targets: every physics step writes the mounted jug's pose (the commanded stage pose); the count is filled in at the end.
                # Cup and particle poses are never written in either mode.
                object_pose_commands_after_reset=0,object_pose_command_scope='kinematic mounted jug only' if kinematic else 'none',particle_pose_commands_after_reset=0,
                source_code_sha256=hashlib.sha256(SOURCE_BYTES).hexdigest(),implementation={n:sha(ROOT/'scripts'/n) for n in TESTED_SCRIPTS})
    snapshot=out/'tested_scripts';snapshot.mkdir()
    for name in TESTED_SCRIPTS:shutil.copy2(ROOT/'scripts'/name,snapshot/name)
    from isaacsim import SimulationApp
    gpu=int(os.environ.get('ISAAC_GPU_INDEX','0'))
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=8,create_new_stage=False,
                           extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']))
    env=None;planner=None;decision_limit=False
    try:
        signal.signal(signal.SIGTERM,terminate)  # the wrapper's timeout sends SIGTERM; default handling would skip the finally block below
        import omni.usd,omni.physx,carb
        from omni.physx.bindings import _physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation,RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_PARTICLES_TO_USD,True);carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_TO_USD,True)
        SimulationManager.enable_usd_notice_handler(True)
        from pxr import UsdPhysics
        path,meta=derive_scene(a.clip,out,a.stage_mode)
        ctx=omni.usd.get_context();ctx.open_stage(str(path))
        for _ in range(10):app.update()
        stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        world=World(physics_dt=DT,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
        world.get_physics_context().enable_gpu_dynamics(True);world.get_physics_context().set_broadphase_type('GPU')
        robot=None if kinematic else world.scene.add(Articulation(STAGE,name='pour_stage'))
        vessels=world.scene.add(RigidPrim([PITCHER,CUP],name='vessels',reset_xform_properties=False,track_contact_forces=True,contact_filter_prim_paths_expr=[[CUP],[PITCHER]],max_contact_count=4096))
        if list(vessels.prim_paths)!=[PITCHER,CUP]:raise RuntimeError(f'Vessel view order {list(vessels.prim_paths)}; sample() expects [pitcher, cup]')
        # kinematic_targets: a second, kinematic-only view of the jug for set_kinematic_targets (omni.physics.tensors asks for a view
        # without dynamic bodies); prepare_contact_sensors=False so that it writes no attribute. Measurement stays on the vessels view.
        jug=world.scene.add(RigidPrim([PITCHER],name='kinematic_jug',reset_xform_properties=False,prepare_contact_sensors=False)) if kinematic else None
        authored_points=particle_points(stage);authored_positions=[meta['initial_pitcher_position_m'],meta['initial_cup_position_m']]
        start=dict(kinematic_bodies_initialized=False)
        view=start_physics_without_warmup(app,ctx,[w for w in (robot,vessels,jug) if w is not None],kinematic=kinematic,info=start)
        try:kind=view.get_object_type(PITCHER);kind=getattr(kind,'name',str(kind)).split('.')[-1]
        except Exception as exc:kind=f'unavailable ({exc!r})'
        kinematic_enabled=UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(PITCHER)).GetKinematicEnabledAttr().Get()  # composed value PhysX parsed
        report.update(jug_tensor_object_type=kind,jug_kinematic_enabled=kinematic_enabled,**start)
        if (kind!='RigidBody' and not kind.startswith('unavailable')) or bool(kinematic_enabled)!=kinematic:
            raise RuntimeError(f'Jug loaded as {kind} with kinematicEnabled={kinematic_enabled}; {a.stage_mode} needs a {"kinematic" if kinematic else "dynamic"} RigidBody')
        report['jug_physics_object']=JUG_PHYSICS_OBJECT[a.stage_mode]  # Kinematic = RigidBody + kinematicEnabled; the tracking check at every sample keeps it honest
        positions,_=vessels.get_world_poses();check=initial_state_check(authored_points,particle_points(stage),authored_positions,positions,vessels.get_velocities())
        report.update(initialization=INIT_SEQUENCE,unrecorded_warmup_steps=0,**check)
        if not check['initial_state_preserved']:raise RuntimeError(f'Initialization changed the authored state before the first step: {check}')
        if not kinematic:robot.set_joint_position_targets(np.zeros((1,len(robot.dof_names)),np.float32))  # drive targets only; the joint state is the authored zero, not rewritten
        env=PourEnvironment(a,out,meta,stage,world,robot,vessels,omni.physx.get_physx_simulation_interface(),authored_points,jug)
        report['initial_joint_positions_max_abs']=float(np.abs(env.measured_joints()).max())  # kinematic: the joint vector of the float32 pose readback
        env.settle_and_gate(a.settle_s,a.settle_max_s)
        report.update(initial_water_ml=env.initial['water'],initial_state_source=env.initial_state_source,settled_water_ml=env.settled_water,initial_settle_s=env.episode_start_t,initial_tilt_deg=env.initial['pitcher']['tilt_deg'],stage_joint_names=env.names,
                      settled_joint_z_m=float(env.frames[-1]['stage_joint_positions'][env.index['joint_z']]))  # dynamic: about -1.4e-4 m when jug and water (0.29 kg) load the 20000 N/m drive; kinematic: readback noise
        print('POUR_INITIAL',json.dumps(dict(water=env.initial['water'],tilt_deg=env.initial['pitcher']['tilt_deg'],settle_s=env.episode_start_t,joints=env.names,stage_mode=a.stage_mode)),flush=True)
        if a.mode=='astra':
            from v2d_autonomous_policy import AutonomousPlanner,schema,run_loop
            from component_source_context import load_context, attach_context
            task = build_task(a.clip, env, meta)
            for key in ('source_user_id', 'source_explicit_persona', 'source_persona_evidence', 'source_user_information_role'):
                task.pop(key, None)
            task = attach_context(task, load_context(ROOT, a.clip))
            planner=AutonomousPlanner(a.planner_spool,task,schema(list(env.skills),['pitcher'],env.targets),max_decisions=a.max_decisions);env.planner=planner
            report['autonomous']=run_loop(env,planner,max_actions=MAX_ACTIONS,max_sim_seconds=EPISODE_S);report['astra_decisions']=planner.decisions
            if report['autonomous']['status']!='model_finished':env.hold(1.,'completion_window')
        else:report['scripted_events']=run_script(env,control_script(a.mode,a.persona,a.control_hold_s))
        report.update(env.evaluate());report.update(status='COMPLETED',physics_seconds=env.t,recorded_samples=len(env.frames),is_astra_evaluation=a.mode=='astra')
        print('POUR_RESULT',json.dumps({k:report[k] for k in ['status','task','personalized_goal_state_task_success']},default=str),flush=True)
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());print(report['traceback'],flush=True)
        decision_limit=isinstance(exc,RuntimeError) and str(exc)=='Astra decision budget exhausted; no scripted fallback'
        if isinstance(exc,Terminated):report['termination_reason']='terminated_by_signal'
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)  # a SIGTERM during the evidence writes must not skip them; the handler above raised at most once
        if planner is not None:report['astra_decisions']=planner.decisions;planner.close('completed' if report['status']=='COMPLETED' else 'error')
        if env is not None:
            report['first_sample_kick']=env.first_sample_kick  # displacement from the authored lattice at the first recorded sample
            report.update(max_jug_pose_error_m=env.max_jug_pose_error_m,max_jug_orientation_error_deg=env.max_jug_orientation_error_deg,  # commanded vs measured jug pose, max over samples
                          object_pose_commands_after_reset=env.n if env.kinematic else 0)  # one kinematic target per physics step
            if 'task' not in report and env.trace and env.initial is not None:
                # A decision cap or a loop exception is an executed trial: score the terminal state without moving the stage.
                try:report.update(env.evaluate());report.update(physics_seconds=env.t,recorded_samples=len(env.frames),terminal_state_scored_after_exception=True)
                except Exception as scoring_exc:report['terminal_scoring_error']=repr(scoring_exc)
            if decision_limit and 'task' in report:report.update(status='COMPLETED',termination_reason='decision_limit',autonomous=dict(status='decision_limit',events=env.events))
            write_json(out/'measurements.json',env.frames);write_json(out/'bound_config.json',env.config)
        write_json(out/'result.json',report)  # the summary the job reads goes first; the trace below is the largest write
        if env is not None and env.trace:
            tmp=out/'water_trace.npz.tmp'
            with tmp.open('wb') as fh:np.savez_compressed(fh,**env.trace_arrays(),labels=np.array([r['label'] for r in env.trace]))
            os.replace(tmp,out/'water_trace.npz')
        app.close()
    return 0 if report['status']=='COMPLETED' else 2


if __name__=='__main__':raise SystemExit(main())
