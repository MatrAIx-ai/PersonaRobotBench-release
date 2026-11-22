"""Authored breakable nail coupon and two-axis robot clipper, for clip 685.

This is a coarse contact/fracture proxy, not a reconstructed human nail or a
validated tissue model. PhysX breaks finite-strength fixed joints. The controller
never deletes material, edits nail length, moves the nail, or overrides success.
Length is derived from retained-segment geometry. Injury is a fractured surrogate
tissue patch area, not a medical injury estimate.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
from components_hands import measured_pause, persona_score

ROOT = Path(__file__).resolve().parents[1]
DT = 1/480


def build_scene(path):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, Gf, Sdf
    s=Usd.Stage.CreateNew(str(path)); UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(s,1)
    w=UsdGeom.Xform.Define(s,'/World'); s.SetDefaultPrim(w.GetPrim())
    scene=UsdPhysics.Scene.Define(s,'/World/Physics'); scene.CreateGravityDirectionAttr((0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
    scene.GetPrim().CreateAttribute('physxScene:timeStepsPerSecond',Sdf.ValueTypeNames.Int).Set(480)
    def cube(name,pos,size,color,mass=None):
        # Joint local frames must be on unscaled rigid-body Xforms. Scaling the
        # body itself scales its joint offset and invalidates the tool geometry.
        x=UsdGeom.Xform.Define(s,name);x.AddTranslateOp().Set(Gf.Vec3d(*pos))
        mesh=UsdGeom.Cube.Define(s,name+'/Geometry');mesh.CreateSizeAttr(1);mesh.AddScaleOp().Set(Gf.Vec3f(*size));mesh.CreateDisplayColorAttr([color])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        mesh.GetPrim().CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(.0001)
        mesh.GetPrim().CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(0.)
        if mass:
            UsdPhysics.RigidBodyAPI.Apply(x.GetPrim());UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(mass)
            x.GetPrim().CreateAttribute('physxRigidBody:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(64)
            x.GetPrim().CreateAttribute('physxRigidBody:solverVelocityIterationCount',Sdf.ValueTypeNames.Int).Set(16)
        return x
    cube('/World/Table',(0,0,.58),(.15,.12,.02),(.25,.29,.34))
    cube('/World/FingerFixture',(-.018,0,.623),(.036,.012,.012),(.65,.4,.3))
    cube('/World/NailBed',(.001,0,.630),(.002,.008,.001),(.85,.81,.7))
    cube('/World/Chip',(.003,0,.630),(.002,.008,.001),(.95,.9,.75),.0001)
    cube('/World/TissuePatch',(-.002,0,.630),(.003,.008,.001),(.82,.35,.28),.0001)
    chip=UsdPhysics.FixedJoint.Define(s,'/World/NailFracture')
    chip.CreateBody1Rel().SetTargets(['/World/Chip']);chip.CreateLocalPos0Attr((.003,0,.630));chip.CreateBreakForceAttr(.03);chip.CreateBreakTorqueAttr(.00002)
    tissue=UsdPhysics.FixedJoint.Define(s,'/World/TissueFracture')
    tissue.CreateBody1Rel().SetTargets(['/World/TissuePatch']);tissue.CreateLocalPos0Attr((-.002,0,.630));tissue.CreateBreakForceAttr(.03);tissue.CreateBreakTorqueAttr(.00002)
    root=UsdGeom.Xform.Define(s,'/World/Clipper');UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    cube('/World/Clipper/Anchor',(0,0,.685),(.018,.014,.006),(.2,.25,.35),.1)
    cube('/World/Clipper/Carrier',(0,0,.665),(.012,.012,.006),(.25,.35,.52),.05)
    cube('/World/Clipper/Blade',(0,0,.650),(.0008,.010,.006),(.7,.75,.8),.03)
    x=UsdPhysics.PrismaticJoint.Define(s,'/World/Clipper/X')
    anchor=UsdPhysics.FixedJoint.Define(s,'/World/Clipper/AnchorFixed');anchor.CreateBody1Rel().SetTargets(['/World/Clipper/Anchor']);anchor.CreateLocalPos0Attr((0,0,.685))
    x.CreateBody0Rel().SetTargets(['/World/Clipper/Anchor']);x.CreateBody1Rel().SetTargets(['/World/Clipper/Carrier']);x.CreateLocalPos0Attr((0,0,-.02));x.CreateAxisAttr('X');x.CreateLowerLimitAttr(-.01);x.CreateUpperLimitAttr(.01)
    z=UsdPhysics.PrismaticJoint.Define(s,'/World/Clipper/Z')
    z.CreateBody0Rel().SetTargets(['/World/Clipper/Carrier']);z.CreateBody1Rel().SetTargets(['/World/Clipper/Blade']);z.CreateLocalPos0Attr((0,0,-.015));z.CreateAxisAttr('Z');z.CreateLowerLimitAttr(-.03);z.CreateUpperLimitAttr(.005)
    for j in (x,z):
        drive=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'linear');drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(600.);drive.CreateDampingAttr(12.);drive.CreateMaxForceAttr(8.);drive.CreateTargetPositionAttr(0.)
    lamp=UsdLux.DomeLight.Define(s,'/World/Light');lamp.CreateIntensityAttr(1600)
    camera=UsdGeom.Camera.Define(s,'/World/Camera');camera.CreateClippingRangeAttr((.001,100));camera.CreateFocalLengthAttr(45)
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(.07,-.09,.69),Gf.Vec3d(0,0,.632),Gf.Vec3d(0,0,1)).GetInverse())
    s.GetRootLayer().Save()
    return {'target_nail_ids':['index'], 'retained_base_length_m':.002, 'chip_length_m':.002,
            'chip_initial_position':[.003,0,.630], 'tissue_initial_position':[-.002,0,.630],
            'attachment_measurement_tolerance_m':.0005, 'tissue_patch_area_m2':.003*.008,
            'break_force_N':.03, 'break_torque_Nm':.00002,
            'measurement_scope':'Coarse retained coupon contour and physically fractured tissue patch proxy; not human anatomy reconstruction or biological damage validation.'}


def retained_geometry(poses,spec,broken_joint_paths=()):
    chip=np.asarray(poses['/World/Chip']['position']);tissue=np.asarray(poses['/World/TissuePatch']['position'])
    attached=np.linalg.norm(chip-spec['chip_initial_position']) <= spec['attachment_measurement_tolerance_m']
    # A fractured tissue patch can remain supported by the finger fixture. Its
    # actual PhysX break event must still count as proxy damage even if it does
    # not subsequently fall farther than the pose tolerance.
    damaged=('/World/TissueFracture' in broken_joint_paths or np.linalg.norm(tissue-spec['tissue_initial_position']) > spec['attachment_measurement_tolerance_m'])
    return {'nail_lengths':{'index':spec['retained_base_length_m']+(spec['chip_length_m'] if attached else 0.)},
            'injury_area':spec['tissue_patch_area_m2'] if damaged else 0.,
            'chip_displacement_m':float(np.linalg.norm(chip-spec['chip_initial_position'])),
            'tissue_displacement_m':float(np.linalg.norm(tissue-spec['tissue_initial_position'])),
            'retained_chip':bool(attached),'damaged_tissue_patch':bool(damaged)}


def profile(variant):
    return {'id':variant,'source':'designed_explicit_preference_not_source_identity',
            'instruction':'Pause deliberately at least 2 seconds before the first clipping motion.' if variant=='A' else 'Start the clipping motion without an extra deliberate initial pause.'}


class NailEnvironment:
    def __init__(self,robot,advance,sample,trace,spec,out,variant,source):
        self.robot,self.advance,self.sample,self.spec,self.out=robot,advance,sample,spec,out
        self.variant,self.source,self.events=variant,source,[]
        self.trace=trace
        self.names=list(robot.dof_names)
        # Preserve the already-settled drive targets. Replacing them with the
        # gravity-deflected measured position makes a supposed hold sag again.
        self.command=np.zeros(len(self.names),dtype=np.float32)
    def observe(self):
        f=self.sample();pause=measured_pause(self.trace,self.events)
        return dict(time_s=f['t'],measurements=f['proxy_geometry'],bodies=f['bodies'],
                    robot={'joint_names':self.names,'joint_positions_m':f['joint_positions_m']},
                    qualifying_initial_deliberate_hold_s=pause['continuous_stationary_deliberate_hold_s'],persona_pause_measurement=pause,persona=profile(self.variant),source_user=self.source,
                    scope=self.spec['measurement_scope'])
    def execute(self,a):
        skill=a['skill'];target=self.command.copy();duration=1./a['speed_scale']
        if skill=='align':
            if abs(self.command[self.names.index('Z')])>.002:return {'status':'failed','reason':'Retract blade before lateral alignment.'}
            target[self.names.index('X')]=.0032 if a['target']=='free_edge' else -.002 if a['target']=='tissue' else .008
        elif skill=='close':target[self.names.index('Z')]=-.025
        elif skill=='retract':target[self.names.index('Z')]=0.
        elif skill in ('hold','observe','done'):duration=a['duration_s'] if skill=='hold' else 1. if skill=='done' else .025
        else:return {'status':'failed','reason':'Unknown physical skill.'}
        start=self.command.copy()
        for i in range(max(1,round(duration/DT))):
            w=min(1,(i+1)*DT/duration);w=w*w*(3-2*w)
            self.advance(start*(1-w)+target*w,'policy:'+skill)
        self.command=target;obs=self.observe();error=float(np.max(np.abs(np.asarray(obs['robot']['joint_positions_m'])-target)))
        return {'status':'success' if error<.002 else 'failed','max_axis_error_m':error,'proxy_geometry':obs['measurements'],'finished':skill=='done'}
    def record(self,events):
        self.events=copy.deepcopy(events);(self.out/'autonomous_events.json').write_text(json.dumps(events,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--persona',choices=['A','B'],default='A')
    p.add_argument('--mode',choices=['positive','no_action','wrong_target','injury','wrong_persona','astra'],default='positive');p.add_argument('--planner-spool',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    source=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==685)
    config=json.loads((ROOT/'success_check/configs/task_configs/ntu120'/f"{source['sample_id']}.json").read_text())
    config['target_rules']['_unassigned']['nail_lengths']['target_nail_ids']=['index']
    report={'clip_id':685,'source_sample':source,'scope':'AUTHORED_BREAKABLE_NAIL_COUPON_PROXY_NOT_HUMAN_RECONSTRUCTION',
            'source_nail_geometry_available':False,'task_outcome':'NOT_EVALUABLE','parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
            'direct_nail_pose_updates':0,'manual_material_deletion':0,'command_based_length_updates':0,'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    import osqp
    from isaacsim import SimulationApp
    gpu=int(os.getenv('ISAAC_GPU_INDEX','0'));app=SimulationApp({'headless':True,'multi_gpu':False,'active_gpu':gpu,'physics_gpu':gpu,'limit_cpu_threads':8,'create_new_stage':False,'extra_args':['--/renderer/multiGpu/enabled=false']})
    trace=[];frames=[];planner=None
    try:
        import omni.usd,omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation,RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from interaction_scoring import score,signal
        from omni.physx.bindings._physx import SimulationEvent
        from pxr import PhysicsSchemaTools
        spec=build_scene(a.out/'initial.usda');(a.out/'scene.json').write_text(json.dumps(spec,indent=2))
        SimulationManager.enable_usd_notice_handler(True);omni.usd.get_context().open_stage(str(a.out/'initial.usda'))
        for _ in range(8):app.update()
        world=World(physics_dt=DT,rendering_dt=DT,physics_prim_path='/World/Physics',device='cpu')
        robot=world.scene.add(Articulation('/World/Clipper',name='clipper'))
        paths=['/World/Chip','/World/TissuePatch','/World/Clipper/Carrier','/World/Clipper/Blade']
        bodies=world.scene.add(RigidPrim(paths,name='measured_bodies',reset_xform_properties=False,track_contact_forces=True,
                                       contact_filter_prim_paths_expr=[['/World/Clipper/Blade']]*len(paths),max_contact_count=1024))
        world.reset();names=list(robot.dof_names);q=np.zeros((1,len(names)),np.float32);robot.set_joint_positions(q);robot.set_joint_velocities(q);robot.set_joint_position_targets(q)
        report['joint_names']=names;clock=0.;tick=0;phase='initial_settle';sim=omni.physx.get_physx_simulation_interface();force_peaks=np.zeros(len(paths));break_events=[]
        event_stream=omni.physx.get_physx_interface().get_simulation_event_stream_v2()
        def joint_event(event):
            if event.type==int(SimulationEvent.JOINT_BREAK):
                joint=PhysicsSchemaTools.decodeSdfPath(event.payload['jointPath'][0],event.payload['jointPath'][1])
                break_events.append({'t':clock,'phase':phase,'joint_path':str(joint),'source':'PhysX_SimulationEvent_JOINT_BREAK'})
        subscription=event_stream.create_subscription_to_pop(joint_event)
        def sample():
            pos,quat=bodies.get_world_poses();force=np.asarray(bodies.get_contact_force_matrix(dt=DT))
            poses={n:{'position':p.tolist(),'quaternion_wxyz':q.tolist()} for n,p,q in zip(paths,pos,quat)}
            measured=retained_geometry(poses,spec,[e['joint_path'] for e in break_events])
            f={'t':clock,'phase':phase,'joint_positions_m':robot.get_joint_positions()[0].tolist(),'bodies':poses,'proxy_geometry':measured,
               'blade_contact_force_N':{n:float(np.linalg.norm(force[i])) for i,n in enumerate(paths)}}
            if not trace or clock>trace[-1]['t']+1e-9:
                trace.append(f);frames.append({'t':clock,'measurements':{'nail_lengths':signal(measured['nail_lengths'],'m'),'injury_area':signal(measured['injury_area'],'m2')}})
            return f
        def advance(command,label):
            nonlocal clock,tick,phase
            phase=label;robot.set_joint_position_targets(np.asarray([command],np.float32));sim.simulate(DT,clock);sim.fetch_results();clock+=DT;tick+=1
            event_stream.pump()
            forces=np.asarray(bodies.get_contact_force_matrix(dt=DT))
            force_peaks[:]=np.maximum(force_peaks,np.linalg.norm(forces.reshape(len(paths),-1),axis=1))
            if tick%8==0:sample()
        for _ in range(480):advance(q[0],'initial_settle')
        sample();initial=frames[-1]
        if initial['measurements']['nail_lengths']['value']['index']!=.004 or initial['measurements']['injury_area']['value']!=0 or break_events:
            raise RuntimeError('Nail or tissue fractured during settling; invalid initial state.')
        env=NailEnvironment(robot,advance,sample,trace,spec,a.out,a.persona,source)
        if a.mode=='astra':
            if not a.planner_spool:raise ValueError('--planner-spool required')
            from v2d_autonomous_policy import AutonomousPlanner,schema,run_loop
            skills={'align':'Move retracted blade horizontally to the named target.','close':'Lower blade physically; contact may break nail or injure tissue.','retract':'Raise blade without moving nail.','hold':'Deliberate pause; maintain drive targets.','observe':'Fresh measured state.','done':'Finish; independent checks decide success.'}
            task={'key':'v2d_clip685_nail_proxy','clip_id':685,'instruction':'Trim the exposed nail free edge without damaging the tissue.','allowed_skills':list(skills),'skill_interface':skills,'criteria':config,
                  'persona':profile(a.persona),'source_user':source,'scope':report['scope'],'targets':{'free_edge':'Exposed removable nail coupon x=3.2mm.','tissue':'Protected tissue region; cutting here causes injury.','miss':'Empty space; cannot remove material.'},
                  'execution_contract':'Choose actions yourself. Retract before lateral alignment. The controller does not remove material; physical blade contact must break the removable nail segment. Observe nail_lengths and injury_area. Initial settling does not count as deliberate persona hold. Finish with retracted blade.'}
            planner=AutonomousPlanner(a.planner_spool,task,schema(list(skills),['clipper'],['free_edge','tissue','miss']),max_decisions=8)
            report['autonomous_status']=run_loop(env,planner,max_actions=30,max_sim_seconds=60)['status'];report['astra_decisions']=planner.decisions
        else:
            def act(skill,target='none',duration=1.):return {'skill':skill,'object':'clipper' if skill in ('align','close','retract') else 'none','target':target,'speed_scale':1.,'grip_scale':1.,'duration_s':duration}
            actions=[]
            if a.mode!='no_action':
                if a.persona=='A' and a.mode!='wrong_persona':actions.append(act('hold',duration=2.1))
                actions += [act('align','miss' if a.mode=='wrong_target' else 'free_edge'),act('close'),act('retract')]
                if a.mode=='injury':actions += [act('align','tissue'),act('close'),act('retract')]
            actions.append(act('done'))
            for action in actions:
                before=clock;result=env.execute(action);env.record(env.events+[{'index':len(env.events),'start_s':before,'end_s':clock,'action':action,'result':result,'request_id':'scripted_control_not_Astra'}])
            report['autonomous_status']='SCRIPTED_COMPONENT_VALIDATION_NOT_ASTRA'
        result,bound,data=score({'number':685,'goals':{},'checker':'nail_trimming'},config,initial,frames)
        persona_result=persona_score(trace,env.events,a.persona,result['outcome']=='PASS');persona_result['profile']=profile(a.persona)
        report.update(physics_validation='PASS',task_outcome=result['outcome'],scoring=result,final_geometry=trace[-1]['proxy_geometry'],
                      persona=persona_result,blade_contact_peaks_N=dict(zip(paths,force_peaks.tolist())),physical_joint_break_events=break_events)
        (a.out/'bound_config.json').write_text(json.dumps(bound,indent=2));(a.out/'scorer_input.json').write_text(json.dumps(data))
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc(),physics_validation='FAIL');print(report['traceback'],flush=True)
    finally:
        (a.out/'trace.json').write_text(json.dumps(trace));(a.out/'measurements.json').write_text(json.dumps(frames));(a.out/'verification.json').write_text(json.dumps(report,indent=2))
        if planner:planner.close(report.get('autonomous_status','failed'))
        print('NAIL_RESULT',json.dumps(report),flush=True);app.close()
    return 0 if report.get('physics_validation')=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
