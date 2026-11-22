"""Finite CS01 appliance mechanics/stability check, not robot task success."""
import argparse,hashlib,json,os,socket,traceback
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--settle-seconds',type=float,default=3.);p.add_argument('--physics-hz',type=int,choices=[480,960],default=480);a=p.parse_args();assert a.settle_seconds>=3;a.output.mkdir(parents=True,exist_ok=True)
from isaacsim import SimulationApp
gpu=int(os.environ.get('ISAAC_GPU_INDEX','7'));app=SimulationApp({'headless':True,'multi_gpu':False,'active_gpu':gpu,'physics_gpu':gpu,'create_new_stage':False,'limit_cpu_threads':6,'extra_args':['--/app/vulkan=true','--/renderer/multiGpu/enabled=false']})
report={'status':'FAIL','host':socket.gethostname(),'scope':'Appliance mechanics and unmanipulated inventory only; source robot frozen for this diagnostic; no task or mobile-policy success'}
world=None
try:
    import omni.usd,omni.physx,omni.replicator.core as rep
    from pxr import Usd,UsdGeom,UsdPhysics,Gf
    from isaacsim.core.api import World
    from isaacsim.core.prims import RigidPrim
    from PIL import Image
    case=json.loads((a.scene/'case.json').read_text());spec=case['object_scene_spec'];before=hashlib.sha256(Path(case['motion_path']).read_bytes()).hexdigest();assert before==case['motion_sha256']
    ctx=omni.usd.get_context();ctx.open_stage(str(a.scene/'source_scene.usda'));stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
    for prim in stage.Traverse():
        if '/Actors/' not in str(prim.GetPath()):continue
        for attr in prim.GetAttributes():
            if attr.GetTimeSamples():v=attr.Get(0);attr.Clear();attr.Set(v)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.IsA(UsdPhysics.Joint):UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
    dt=1/a.physics_hz;world=World(physics_dt=dt,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
    props={n:world.scene.add(RigidPrim(o['path'],name=n,reset_xform_properties=False)) for n,o in spec['objects'].items()}
    mechanisms=[('door',spec['appliance']['door']['path'],spec['appliance']['door']['hinge'],'angular',-94.)]+[(n,v['path'],v['joint'],'linear',.04) for n,v in spec['appliance']['racks'].items()]
    moving={n:world.scene.add(RigidPrim(path,name=n,reset_xform_properties=False)) for n,path,*_ in mechanisms}
    for n,path,joint,kind,target in mechanisms:
        prim=stage.GetPrimAtPath(joint);assert prim and UsdPhysics.Joint(prim).GetJointEnabledAttr().Get() is not False
        assert not UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(path)).GetKinematicEnabledAttr().Get()
    world.reset();sim=omni.physx.get_physx_simulation_interface();clock=0.;speed_history=[]
    def advance(seconds,collect=False):
        global clock
        for k in range(round(seconds*a.physics_hz)):
            sim.simulate(dt,clock);sim.fetch_results();clock+=dt
            if collect and k>=round((seconds-.5)*a.physics_hz):speed_history.append({n:float(np.linalg.norm(b.get_velocities()[0,:3])) for n,b in props.items()})
    advance(a.settle_seconds,True);settled={n:{'position':b.get_world_poses()[0][0].tolist(),'quaternion_wxyz':b.get_world_poses()[1][0].tolist(),'max_speed_last_half_second_m_s':max(s[n] for s in speed_history)} for n,b in props.items()}
    before_poses={n:b.get_world_poses() for n,b in moving.items()}
    for n,path,joint,kind,target in mechanisms:UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(joint),kind).GetTargetPositionAttr().Set(target)
    advance(2.);changes={}
    for n,b in moving.items():
        pos,q=b.get_world_poses();p0,q0=before_poses[n];changes[n]={'translation_m':float(np.linalg.norm(pos[0]-p0[0])),'rotation_deg':float(np.rad2deg(2*np.arccos(np.clip(abs(float(q[0]@q0[0])),0,1))))}
    camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));center=np.mean([v['position'] for v in settled.values()],axis=0);eye=center+np.array([1.5,-1.4,1.2]);camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse());camera.CreateFocalLengthAttr(24.)
    product=rep.create.render_product('/World/Camera',(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
    for _ in range(4):rep.orchestrator.step(rt_subframes=4,delta_time=0.)
    Image.fromarray(np.asarray(rgb.get_data(),np.uint8)[:,:,:3]).save(a.output/'repaired_appliance.png')
    checks={'door_moves':changes['door']['rotation_deg']>2.,'lower_slide_moves':changes['lower']['translation_m']>.025,'upper_slide_moves':changes['upper']['translation_m']>.025,
        'all18_at_rest':all(v['max_speed_last_half_second_m_s']<=spec['config']['task_rules']['max_speed_m_s'] for v in settled.values()),'all18_finite_and_retained_height':all(np.isfinite(v['position']).all() and v['position'][2]>.2 for v in settled.values())}
    report.update(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,settled_objects=settled,joint_motion=changes,source_sha256=before,source_archive_unchanged=hashlib.sha256(Path(case['motion_path']).read_bytes()).hexdigest()==before,
        scene_sha256=hashlib.sha256((a.scene/'source_scene.usda').read_bytes()).hexdigest(),moving_appliance_joints=3,settle_seconds=a.settle_seconds,physics_hz=a.physics_hz,task_outcome='NOT_EVALUABLE')
except Exception:report['error']=traceback.format_exc();print(report['error'],flush=True)
finally:
    (a.output/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    if world:world.stop();World.clear_instance()
    app.close()
