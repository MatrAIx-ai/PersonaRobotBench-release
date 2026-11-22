"""Independently re-score recorded contacts and audit actual CLI/sensor/video evidence."""
from pathlib import Path
import argparse,gzip,hashlib,json,sys
import numpy as np
from PIL import Image
import cv2
parser=argparse.ArgumentParser();parser.add_argument('--repo',type=Path,required=True);parser.add_argument('runs',type=Path,nargs='+');parser.add_argument('--media-dir',type=Path,required=True);parser.add_argument('--source-overrides',type=Path);args=parser.parse_args()
SRC=args.repo.resolve()
sys.path[:0]=[str(SRC),str(SRC/'tasks')]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
from scripts.astra_demo_recorded_sources import RecordedSources
from scripts.repository_paths import repository_path
sources=RecordedSources(SRC,args.source_overrides)
def sha(p):return sources.sha(p)

def verify(run):
    r=read(run/'report.json');sources.configure(r['source_sha256']);tid=r['task_id'];persona=r['persona'];trace=json.loads(gzip.decompress((run/'trace.json.gz').read_bytes()))
    if tid==110:
        from stamp_press_operation.task_logic import evaluate
        from scripts.press_cycle_skills import validate_skill_action,prepare_skill_input
        result=evaluate(trace,persona,read(SRC/'tasks/stamp_press_operation/config/task.json'))
        wrong=evaluate(trace,'B' if persona=='A' else 'A',read(SRC/'tasks/stamp_press_operation/config/task.json'))
        assert result==r['evaluation'] and wrong==r['wrong_persona_evaluation']
    elif tid==68:
        from scripts.transfer_task_logic import TransferLogic
        from scripts.transfer_visual_skills import validate_skill_action,prepare_skill_input
        logic=TransferLogic(SRC/'tasks/lifted_transfer')
        state={'container':{k:trace[-1][k] for k in ('position','orientation_wxyz')},'_trajectory':trace}
        result=logic.evaluate(state,persona);wrong=logic.evaluate(state,'B' if persona=='A' else 'A')
        stationary=np.linalg.norm(trace[-1]['linear_velocity_m_s'])<.015 and np.linalg.norm(trace[-1]['angular_velocity_rad_s'])<.1
        for value,recorded in [(result,r['evaluation']),(wrong,r['wrong_persona_evaluation'])]:
            value['checks']['objects_stationary']=bool(stationary);value['success']=bool(value['success'] and stationary)
            assert value['checks']==recorded['checks'] and value['metrics']==recorded['metrics'] and value['success']==recorded['success']
    else:raise ValueError(tid)
    assert r['status']=='ok' and r['success'] and result['success'] and not wrong['success']
    assert all(r['runtime_checks'].values())
    assert all(sha(SRC/name)==h for name,h in r['source_sha256'].items()),'Source digest changed'
    dt=r['physics_dt'];assert len(trace)==r['steps']+1
    assert all(abs(v['time_s']-i*dt)<1e-7 for i,v in enumerate(trace))
    usages=[]
    for call in r['inference_calls']:
        i=call['request_index'];f=run/'exchange'/f'inference_{i:03d}';public=read(f/'public_input.json')
        assert set(public)=={'personalized_instruction','image_width','image_height','time_s','robot','previous_skills'}
        assert prepare_skill_input(public['personalized_instruction'],public['robot'],image_width=public['image_width'],image_height=public['image_height'],time_s=public['time_s'],previous_skills=public['previous_skills'])==public
        a=read(f/'action.json');assert validate_skill_action(a,public['image_width'],public['image_height'])==call['action']
        assert sha(f/'robot_camera.png')==call['image_sha256']
        inv=read(f/'invocation.json');assert inv['model']=='gpt-6-astra' and inv['returncode']==0
        events=[json.loads(x) for x in (f/'events.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
        completed=[e for e in events if e['type']=='turn.completed'];assert completed
        assert all(e.get('item',{}).get('type') in {None,'reasoning','agent_message'} for e in events)
        usages.append(completed[-1].get('usage',{}))
        sensors=np.load(run/'observations'/f'{i:03d}'/'sensors.npz',allow_pickle=False)
        assert float(sensors['time_s'][0])==public['time_s']==call['simulation_time_s']
        assert np.array_equal(sensors['joint_positions_rad'][0],public['robot']['joint_positions_rad'])
        assert np.array_equal(np.asarray(Image.open(f/'robot_camera.png')),sensors['rgb'])
    assert len(r['inference_calls'])>=2
    for skill in r['skills']:
        assert skill['model_action']==r['inference_calls'][skill['decision_index']]['action']
        assert skill['completed_time_s']>skill['time_s']
        obs=run/'observations'/f"{skill['decision_index']:03d}"
        depth=np.load(obs/'depth_m.npy',allow_pickle=False);calibration=read(obs/'camera.json')
        if tid==110:
            from scripts.visual_press_controller import estimate_surface
            a=skill['model_action'];motor=skill['controller']
            assert motor['feedback_band_m']==[a['depth_min_m'],a['depth_max_m']]
            assert motor['requested_dwell_s']==a['dwell_seconds']
            assert abs(motor['press_depth_m']-(a['target_depth_m']-.0005))<1e-10
            assert motor['withdrawal_trigger']['continuous_band_time_s']>=a['dwell_seconds']
            pixel=a['target_pixel'];surface=estimate_surface(depth,pixel['x'],pixel['y'],calibration['intrinsics'],np.asarray(calibration['camera_world_opencv']),patch_radius=r['surface_radius'])
            for key in ('point_world_m','inward_normal_world'):assert np.allclose(surface[key],skill['surface'][key],atol=1e-6,rtol=0)
        else:
            from scripts.transfer_depth_refinement import ground_transfer
            assert skill['controller']['method']==skill['model_action']['method']
            geometry=ground_transfer(skill['model_action'],depth,calibration,np.asarray(Image.open(obs/'robot_camera.png')))
            for key in ('source_center_m','destination_center_m'):assert np.allclose(geometry[key],skill['grounding'][key],atol=1e-6,rtol=0)
    video=run/Path(r['video']['path']).name
    if not video.exists():video=args.media_dir/f'task{tid}_{persona}_full.mp4'
    assert sha(video)==r['video']['sha256']
    decoder=cv2.VideoCapture(str(video));assert decoder.isOpened();fps=decoder.get(cv2.CAP_PROP_FPS);frames=0
    while True:
        ok,img=decoder.read()
        if not ok:break
        assert img.shape==(1080,1920,3);frames+=1
    decoder.release();assert frames==r['video']['frame_count']
    timing=[json.loads(x) for x in (run/'camera_timing.jsonl').read_text().splitlines()]
    assert timing and all(x['capture_source']=='fresh_replicator_graph' and x['physics_steps_added_by_capture']==0 and x['dispatcher_compute_after']>x['dispatcher_compute_before'] for x in timing)
    summary={'run':run.name,'task':tid,'persona':persona,'success':True,'native_checks':len(result['checks']),'runtime_checks':len(r['runtime_checks']),
       'opposite_persona_success':wrong['success'],'inference_calls':len(r['inference_calls']),'model_tools_used':False,
       'model_input_matches_saved_sensors':True,'model_actions_drive_motor_parameters':True,'rgbd_grounding_recomputed':True,'source_hashes_match':True,
       'video':{'file':video.name,'frames':frames,'fps':fps,'duration_s':frames/fps},'model_usage':usages,
       'initial_trace_state_sha256':hashlib.sha256(json.dumps(trace[0],sort_keys=True).encode()).hexdigest(),'native_metrics':result['metrics']}
    summary.update(source_compatibility=sources.summary())
    print(json.dumps(summary),flush=True)
if __name__=='__main__':
    for run in args.runs:verify(run)
