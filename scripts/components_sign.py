"""Physical WLASL YES motor-component pilot using the existing Astra planner.

This is an authored wrist fixture, not a full signer/scene reconstruction.
Only measured joint/body poses enter the checker; no source trajectory replay.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
from component_assets import resolve_hand_asset
from components_hands import HandEnvironment, FINGERS, geometry
from components_sign_scene import build_scene
from components_sign_metrics import measurements, score
import components_sign_generation as generation
ROOT=Path(__file__).resolve().parents[1]


class SignEnvironment(HandEnvironment):
    def __init__(self,*args,contract,generation_condition=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.profile=contract['persona']
        self.contract=contract
        self.generation_condition=generation_condition
        self.wrist_index=self.names.index(self.spec['wrist_joint_name'])

    def observe(self):
        f=self.sample(); m=measurements(f,self.spec)
        observation={'time_s':f['t'],'finger_geometry':m['finger_geometry'],
                'wrist_pitch_rad':m['wrist_pitch_rad'],'palm_anchor_error_m':m['palm_anchor_error_m'],
                'robot':{'joint_names':self.names,'joint_positions_rad':f['joint_positions_rad']},
                'source_condition':self.contract['source_condition'],'persona':self.contract['persona'],
                'measurement_provenance':'Actual robot rigid-body poses; no human annotations or commanded targets.'}
        return generation.planner_observation(observation) if self.generation_condition else observation

    def execute(self,a):
        if a['skill']!='wrist': return super().execute(a)
        values={'positive_small':.30,'negative_small':-.30,'positive_large':.55,'negative_large':-.55,'neutral':0.}
        if a['target'] not in values: return {'status':'failed','reason':'Unknown wrist target'}
        target=self.command.copy(); target[self.wrist_index]=values[a['target']]
        start=self.command.copy(); duration=a['duration_s']/a['speed_scale']
        for i in range(max(1,round(duration*240))):
            w=min(1.,(i+1)/(duration*240)); w=w*w*(3-2*w)
            self.advance(start*(1-w)+target*w,'policy:wrist')
        self.command=target; obs=self.observe()
        err=float(np.max(np.abs(np.array(obs['robot']['joint_positions_rad'])-target)))
        return {'status':'success' if err<.12 else 'failed','max_joint_target_error_rad':err,'wrist_pitch_rad':obs['wrist_pitch_rad'],'finished':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--number',type=int,choices=[358],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--contract',type=Path,required=True)
    p.add_argument('--instruction-mode',choices=['gloss','described'],default='described')
    p.add_argument('--generation-condition',choices=generation.CONDITIONS,
                   help='Optional matched Astra prompt experiment; checker/source labels stay private')
    p.add_argument('--mode',choices=['positive','no_action','open_hand','wrist_static','astra'],required=True)
    p.add_argument('--planner-spool',type=Path)
    p.add_argument('--hand-asset',type=Path)
    a=p.parse_args(); generation.check_mode(a.mode,a.generation_condition)
    a.hand_asset=resolve_hand_asset(a.hand_asset,root=ROOT)
    c=json.loads(a.contract.read_text()); a.out.mkdir(parents=True,exist_ok=False)
    source=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==a.number)
    manifest_path=ROOT/'manifests/wlasl.json'
    released=next(x for x in json.loads(manifest_path.read_text())['samples'] if str(x['sample_id'])==str(source['sample_id']))
    identity={'dataset':source['dataset'],'sample_id':str(source['sample_id']),'user_id':str(source['user_id']),
              'semantic_action':source['action'],'variation_id':released['provenance']['source_record']['variation_id']}
    if c['source_condition']!=identity or released['user_id']!=identity['user_id'] or released['action']!=identity['semantic_action']:
        raise ValueError('Source identity mismatch against index/released manifest')
    if c['persona']!={'id':None,'explicit_persona':{},'status':'NOT_VALIDATED'}:
        raise ValueError('No source-persona checker is validated for this contract')
    report={'clip_id':a.number,'source_sample':source,'source_condition':c['source_condition'],
            'source_persona_evaluation':'N/A','persona':{'outcome':'N/A','reason':'No independently validated source-style constraints'},
            'parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
            'contract_sha256':hashlib.sha256(a.contract.read_bytes()).hexdigest(),
            'source_manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            'scope':c['scope'],'task_outcome':'NOT_EVALUABLE','control':'Joint-position drive targets only',
            'full_asl_semantic_validation':'N/A','self_collision_checked':False}
    if a.generation_condition:
        report['generation_experiment']=generation.experiment(a.generation_condition,report['contract_sha256'])
        report['scope']='Matched Astra gesture-prompt generation; fixed YES motor checker is a private diagnostic only.'
    import osqp
    from isaacsim import SimulationApp
    gpu=int(os.getenv('ISAAC_GPU_INDEX','0'))
    app=SimulationApp({'headless':True,'multi_gpu':False,'active_gpu':gpu,'physics_gpu':gpu,
        'limit_cpu_threads':8,'create_new_stage':False,'extra_args':['--/renderer/multiGpu/enabled=false']})
    trace=[]; measured=[]; planner=None
    try:
        import omni.usd,omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation,RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        spec=build_scene(a.out/'initial.usda',a.hand_asset)
        (a.out/'scene.json').write_text(json.dumps(spec,indent=2))
        SimulationManager.enable_usd_notice_handler(True)
        omni.usd.get_context().open_stage(str(a.out/'initial.usda'))
        for _ in range(8): app.update()
        world=World(physics_dt=1/240,rendering_dt=1/240,physics_prim_path='/World/Physics',device='cpu')
        robot=world.scene.add(Articulation('/World/Hand',name='hand'))
        paths=sorted(spec['links'].values())
        bodies=world.scene.add(RigidPrim(paths,name='measured_sign_links',reset_xform_properties=False))
        world.reset(); names=list(robot.dof_names)
        if len(names)!=23 or spec['wrist_joint_name'] not in names: raise ValueError(f'Unexpected DOFs {names}')
        q=np.zeros((1,len(names)),np.float32)
        robot.set_joint_positions(q);robot.set_joint_velocities(q);robot.set_joint_position_targets(q)
        report['joint_names']=names
        clock=0.; tick=0; phase='initial_settle'; sim=omni.physx.get_physx_simulation_interface()
        def sample():
            pos,quat=bodies.get_world_poses()
            poses={n:{'position':p.tolist(),'quaternion_wxyz':r.tolist()} for n,p,r in zip(paths,pos,quat)}
            points={}
            for finger,b in spec['bindings'].items():
                j=paths.index(b['tip_body']);rot=Rotation.from_quat(quat[j,[1,2,3,0]])
                points[finger]={'base':pos[paths.index(b['base'])].tolist(),'middle':pos[paths.index(b['middle'])].tolist(),
                                'tip':(pos[j]+rot.apply(b['tip_local'])).tolist()}
            f={'t':clock,'phase':phase,'joint_positions_rad':robot.get_joint_positions()[0].tolist(),'finger_joints':points,'bodies':poses}
            if not trace or clock>trace[-1]['t']+1e-9:
                trace.append(f)
                if phase!='initial_settle': measured.append(measurements(f,spec))
            return f
        def advance(command,label):
            nonlocal clock,tick,phase
            phase=label;robot.set_joint_position_targets(np.array([command],np.float32))
            sim.simulate(1/240,clock);sim.fetch_results();clock+=1/240;tick+=1
            if tick%4==0: sample()
        for _ in range(240):advance(q[0],'initial_settle')
        sample();env=SignEnvironment(robot,bodies,spec,advance,sample,trace,a.out,'A',source,contract=c,
                                     generation_condition=a.generation_condition)
        # The inherited A/B helper is not exposed: SignEnvironment replaces its
        # observation and no A/B score/profile is used in this source-only trial.
        if a.mode=='astra':
            if not a.planner_spool:raise ValueError('Astra requires spool')
            from v2d_autonomous_policy import AutonomousPlanner,schema,run_loop
            skills={'fold':'Flex one named finger using its physical joint drives.',
                    'extend':'Extend one named finger using its physical joint drives.',
                    'wrist':'Move wrist_pitch to one named absolute target: positive_small=.30, negative_small=-.30, positive_large=.55, negative_large=-.55, neutral=0 radians; duration_s/speed_scale is transition time.',
                    'hold':'Maintain current targets for duration_s; physics continues.',
                    'observe':'Read actual finger and wrist pose.','done':'Finish, holding targets for one second; an independent checker scores the trace.'}
            instruction="Sign 'yes'."
            if a.instruction_mode=='described':instruction+=' '+c['semantic_definition']['text']
            task={'key':f'v2d_clip{a.number}_sign_yes','clip_id':a.number,'instruction':instruction,'instruction_mode':a.instruction_mode,
                  'source_condition':c['source_condition'],'persona':c['persona'],'source_persona_evaluation':'N/A',
                  'user_history':c['user_history'],'history_usage':c['history_usage'],
                  'allowed_skills':list(skills),'skill_interface':skills,'criteria':c['criteria'],
                  'criteria_scope':c['scope'],
                  'execution_contract':'Choose actions yourself; no trajectory playback. The scoped motor checker requires a continuously flexed fist during a wrist excursion from neutral to one sign, across to the opposite sign, back to neutral, then a final neutral fist hold. Fist uses measured thumb and four finger bend thresholds. Wrist is physically actuated, root is fixed. No source-persona claim. Initial settle never counts. S-thumb opposition and arm placement are unverified.',
                  'budget':{'max_actions':30,'max_decisions':6,'max_sim_seconds':50}}
            if a.generation_condition:
                task=generation.planner_task(report['generation_experiment'])
                skills=task['skill_interface']
            planner=AutonomousPlanner(a.planner_spool,task,schema(list(skills),list(FINGERS),['positive_small','negative_small','positive_large','negative_large','neutral']),max_decisions=6)
            result=run_loop(env,planner,max_actions=30,max_sim_seconds=50)
            report['autonomous_status']=result['status'];report['astra_decisions']=planner.decisions
        else:
            def action(skill,obj='none',target='none',duration=1.):
                return {'skill':skill,'object':obj,'target':target,'duration_s':duration,'speed_scale':1.,'grip_scale':1.}
            actions=[]
            if a.mode in ('positive','wrist_static'):actions += [action('fold',f) for f in FINGERS]
            if a.mode in ('positive','open_hand'):
                actions += [action('wrist',target=t) for t in ('positive_small','negative_small','neutral')]
            actions += [action('done')]
            for act in actions:
                before=clock;result=env.execute(act)
                env.record(env.events+[{'index':len(env.events),'start_s':before,'end_s':clock,'action':act,'result':result,'request_id':'scripted_control_not_Astra'}])
            report['autonomous_status']='SCRIPTED_CONTROL_NOT_ASTRA'
        checked=score(measured,c['criteria'],spec['wrist_limit_rad'])
        if a.generation_condition:
            report.update(task_outcome='NOT_EVALUATED',fixed_yes_motor_diagnostic=checked)
        else:
            report.update(task_outcome=checked['outcome'],scoring=checked)
        report.update(physics_validation='PASS_SCOPED' if checked.get('physical_checks_pass') else 'FAIL',
                      final_geometry=geometry(trace[-1]['finger_joints']))
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc(),physics_validation='FAIL')
        if planner:report['astra_decisions']=planner.decisions
        print(report['traceback'],flush=True)
    finally:
        (a.out/'trace.json').write_text(json.dumps(trace))
        (a.out/'measurements.json').write_text(json.dumps(measured))
        (a.out/'verification.json').write_text(json.dumps(report,indent=2))
        if planner:planner.close(report.get('autonomous_status','failed'))
        print('SIGN_RESULT',json.dumps({k:report.get(k) for k in ['task_outcome','physics_validation','autonomous_status','error']}),flush=True)
        app.close()
    return 0 if report.get('physics_validation')=='PASS_SCOPED' else 1


if __name__=='__main__':raise SystemExit(main())
