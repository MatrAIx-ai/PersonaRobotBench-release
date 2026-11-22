"""Bounded native actuation audit; never an isolated motor torque measurement."""
import hashlib,importlib.metadata,json
from pathlib import Path
import numpy as np

def physics_binary_fingerprint():
    result={}
    for line in Path('/proc/self/maps').read_text().splitlines():
        parts=line.split(maxsplit=5)
        if len(parts)!=6:continue
        p=Path(parts[-1]);name=p.name.lower()
        if '.so' not in name or not ('physx' in name or 'physics.tensors' in name or 'physicstensors' in name) or not p.is_file():continue
        result[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    if not any('physx' in Path(k).name.lower() for k in result) or not any('tensor' in Path(k).name.lower() for k in result):raise RuntimeError('Actual PhysX and tensor binaries not identified')
    return result

def runtime_backend(stage):
    import omni.kit.app
    from pxr import UsdPhysics,PhysxSchema
    from isaacsim.core.simulation_manager import SimulationManager
    view=SimulationManager.get_physics_sim_view();scenes=[p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)];assert len(scenes)==1
    api=PhysxSchema.PhysxSceneAPI(scenes[0])
    return dict(kit_build=omni.kit.app.get_app().get_build_version(),isaacsim_version=importlib.metadata.version('isaacsim'),tensor_device=str(view.device),tensor_device_ordinal=view.device_ordinal,gpu_dynamics_enabled=bool(api.GetEnableGPUDynamicsAttr().Get()),solver_type=str(api.GetSolverTypeAttr().Get()))

def validate_calibration(report,backend):
    if report.get('status')!='CALIBRATION_PASS' or report.get('schema')!='b07_native_drive_limit_calibration.v2':raise ValueError('Signed independently checked calibration v2 required')
    if report['backend']!=backend:raise ValueError('Calibration dynamics backend/build differs')
    iterations=report.get('articulation_iterations')
    if not isinstance(iterations,list) or len(iterations)!=2 or any(type(v) is not int for v in iterations) or not 4<=iterations[0]<=255 or not 1<=iterations[1]<=128:raise ValueError('Recorded calibration articulation settings required')
    binaries=report.get('physics_binaries_sha256',{})
    if not binaries or not any('physx' in k.lower() for k in binaries) or not any('tensor' in k.lower() for k in binaries) or any(len(v)!=64 for v in binaries.values()):raise ValueError('PhysX and tensor implementation hashes required')
    expected={(mode,hz,sign) for mode in ('force','acceleration') for hz in (240,480) for sign in (-1,1)}
    seen=set()
    for c in report['cases']:
        key=(c['mode'],c['physics_hz'],c['sign'])
        if key in seen or key not in expected:raise ValueError('Missing/duplicate calibration configurations')
        seen.add(key)
        fields=np.asarray([c['native_cap_readback_Nm'],c['maximum_torque_cap_error_Nm'],c['maximum_inverse_inertia_error'],c['maximum_explicit_effort_Nm']],float)
        if not np.isfinite(fields).all() or abs(fields[0]-.2)>1e-6 or fields[1]>1e-5 or fields[2]>.004 or fields[3]>1e-9 or not c['force_semantics_pass']:raise ValueError('Calibration physical gate failed')
        if c['runtime_drive_type']!={'force':1,'acceleration':2}[c['mode']]:raise ValueError('Runtime drive kind differs')
        if len(c['samples'])!=round(.1*c['physics_hz']):raise ValueError('Incomplete native drive calibration')
        values=np.asarray([[s[k] for k in ('inverse_joint_mass','inferred_native_motor_torque_Nm','explicit_actuation_readback_Nm','velocity_before','velocity_after')] for s in c['samples']],float)
        if not np.isfinite(values).all() or abs(values[:,0]-400.).max()>.004 or abs(values[:,1]-c['sign']*.2).max()>1e-5 or abs(values[:,2]).max()>1e-9:raise ValueError('Raw calibration samples contradict gate summary')
    if seen!=expected:raise ValueError('Both signed bounds and timesteps required')
    return True

def install_native_observer(core,c,calibration_path,entrypoint):
    import omni.physics.tensors as tensors
    from pxr import Usd,UsdPhysics,UsdGeom,PhysxSchema
    path=Path(calibration_path);cal=json.loads(path.read_text());backend=runtime_backend(c['stage']);validate_calibration(cal,backend)
    if hashlib.sha256((path.parent/'calibration_snapshot.py').read_bytes()).hexdigest()!=cal['script_sha256']:raise RuntimeError('Calibration source snapshot changed')
    if backend['tensor_device_ordinal']!=-1 or backend['gpu_dynamics_enabled'] or backend['solver_type']!='TGS':raise RuntimeError('Untested dynamics backend')
    binaries=physics_binary_fingerprint()
    if any(binaries.get(k)!=v for k,v in cal['physics_binaries_sha256'].items()):raise RuntimeError('Calibrated PhysX implementation changed')
    robot=c['robot'];names=c['names'];caps=np.asarray(robot.get_max_efforts())[0].copy();kinds=np.asarray(robot._physics_view.get_drive_types())[0].copy();gains=[np.asarray(g)[0].copy() for g in robot.get_gains()];velcaps=np.asarray(robot.get_joint_max_velocities())[0].copy()
    assert len(names)==43 and caps.shape==(43,) and np.isfinite(caps).all() and (caps>0).all() and set(kinds.tolist())<={1,2}
    if UsdGeom.GetStageMetersPerUnit(c['stage'])!=1.:raise RuntimeError('Uncalibrated length units')
    joints={p.GetName():p for p in Usd.PrimRange(c['stage'].GetPrimAtPath('/World/Robot')) if p.IsA(UsdPhysics.RevoluteJoint)}
    rows=[]
    for i,name in enumerate(names):
        drive=UsdPhysics.DriveAPI.Get(joints[name],'angular');kind=drive.GetTypeAttr().Get();cap=drive.GetMaxForceAttr().Get()
        if kind!={1:'force',2:'acceleration'}[int(kinds[i])] or cap is None or not np.isclose(cap,caps[i],rtol=0,atol=1e-5):raise RuntimeError('USD/runtime native motor configuration mismatch')
        rows.append(dict(joint=name,drive_type=kind,runtime_effort_cap_Nm=float(caps[i]),usd_max_force=float(cap),runtime_velocity_cap_rad_s=float(velcaps[i]),kp=float(gains[0][i]),kd=float(gains[1][i])))
    roots=[p for p in Usd.PrimRange(c['stage'].GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.ArticulationRootAPI)];assert len(roots)==1
    art=PhysxSchema.PhysxArticulationAPI(roots[0]);iterations=(art.GetSolverPositionIterationCountAttr().Get(),art.GetSolverVelocityIterationCountAttr().Get())
    if list(iterations)!=cal.get('articulation_iterations'):raise RuntimeError(f'Uncalibrated articulation iterations:task{iterations},certificate{cal.get("articulation_iterations")}')
    frozen=c['out']/'native_actuation_observer_snapshot.py';frozen.write_bytes(Path(__file__).read_bytes());(c['out']/'native_limit_calibration.json').write_bytes(path.read_bytes());(c['out']/'native_observer_entrypoint.py').write_bytes(Path(entrypoint).read_bytes())
    report=dict(schema='b07_bounded_native_actuation.v1',scope=__doc__,method='Native drive-cap enforcement calibrated by independent acceleration/inertia inference;not task-episode isolated torque telemetry',backend=backend,physics_binaries_sha256=binaries,articulation_iterations=list(iterations),calibration_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),observer_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),entrypoint_sha256=hashlib.sha256(Path(entrypoint).read_bytes()).hexdigest(),joints=rows,physics_steps=0,maximum_explicit_effort_input_Nm=0.,mutation_attempts=[],source_motion_modified=False)
    # All experiment actuation is native position targets. Reject public changes
    # after initialization; frozen controller/dependency snapshots cover direct
    # private-API routes. This is not a sandbox against hostile policy code.
    blocked=('set_joint_efforts','set_max_efforts','set_gains','set_joint_max_velocities','set_joint_positions','set_joint_velocities','set_world_poses','set_velocities')
    for name in blocked:
        if not hasattr(robot,name):continue
        def reject(*args,_name=name,**kwargs):
            report['mutation_attempts'].append(_name);raise RuntimeError('Native audit forbids post-initialization '+_name)
        setattr(robot,name,reject)
    previous=c.get('record_fn',core.record)
    def record(context,command):
        previous(context,command);explicit=np.asarray(robot.get_applied_joint_efforts())[0].copy()
        if not np.isfinite(explicit).all() or abs(explicit).max()>1e-9:raise RuntimeError('Explicit actuation bypasses calibrated native drives')
        context['trace'][-1]['native_explicit_effort_input_Nm']=explicit;report['physics_steps']+=1;report['maximum_explicit_effort_input_Nm']=max(report['maximum_explicit_effort_input_Nm'],float(abs(explicit).max()))
    c['record_fn']=record;c['provenance']['bounded_native_actuation']=report
    def finish():
        report['runtime_caps_gains_and_types_unchanged']=bool(np.array_equal(np.asarray(robot.get_max_efforts())[0],caps) and np.array_equal(np.asarray(robot._physics_view.get_drive_types())[0],kinds) and np.array_equal(np.asarray(robot.get_joint_max_velocities())[0],velcaps) and all(np.array_equal(np.asarray(g)[0],before) for g,before in zip(robot.get_gains(),gains)))
        if not report['runtime_caps_gains_and_types_unchanged'] or report['mutation_attempts']:raise RuntimeError('Native actuation audit invalidated')
        report['status']='BOUNDED_NATIVE_ACTUATION_VERIFIED';(c['out']/'bounded_native_actuation.json').write_text(json.dumps(report,indent=2));return report
    c['finish_controller_adapter']=finish
    return report
