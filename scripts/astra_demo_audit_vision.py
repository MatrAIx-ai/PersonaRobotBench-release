"""Independent saved-evidence audit. Re-scores traces and checks CLI provenance."""
from pathlib import Path
import argparse,gzip,hashlib,json,sys
import numpy as np
from PIL import Image
import cv2
parser=argparse.ArgumentParser();parser.add_argument('--repo',type=Path,required=True);parser.add_argument('runs',type=Path,nargs='+');parser.add_argument('--media-dir',type=Path,required=True);parser.add_argument('--source-overrides',type=Path);args=parser.parse_args()
SRC=args.repo.resolve()
sys.path[:0]=[str(SRC),str(SRC/'tasks'),str(SRC/'backup_tasks')]
from portrait_shutter_timing.task_logic import evaluate as portrait_evaluate
from beverage_selection.trajectory import evaluate_trace as beverage_evaluate
from scripts.timed_visual_skills import validate_skill_action,prepare_skill_input
from persona_bridge.astra_manipulation import validate_manipulation_action,prepare_manipulation_input
def read(p):return json.loads(p.read_text(encoding='utf-8'))
from scripts.astra_demo_recorded_sources import RecordedSources
from scripts.repository_paths import repository_path
sources=RecordedSources(SRC,args.source_overrides)
def sha(p):return sources.sha(p)

def verify(run):
    report=read(run/'report.json');sources.configure(report['source_sha256']);task=report['task_id'];persona=report['persona']
    trace=json.loads(gzip.decompress((run/'trace.json.gz').read_bytes()))
    evaluate=(lambda t,p:portrait_evaluate(t,p,read(repository_path('tasks/portrait_shutter_timing/config/task.json', SRC)))) if task==111 else beverage_evaluate
    result=evaluate(trace,persona);wrong=evaluate(trace,'B' if persona=='A' else 'A')
    if task==18:
        from beverage_selection.task_logic import evaluate as geometry_evaluate
        state=trace[-1]['objects'];geo=geometry_evaluate(state,persona)
        stationary=all(np.linalg.norm(v[0])<.015 and np.linalg.norm(v[1])<.1 for v in trace[-1]['velocities'].values())
        geo['checks']['objects_stationary']=bool(stationary);geo['success']=bool(geo['success'] and stationary);geo['final_object_state']=state
        result.update(geometric_diagnostic=geo,wrong_persona_success=wrong['success'],final_object_state=state)
    assert result==report['evaluation'] and wrong==report['wrong_persona_evaluation'],'Native re-score mismatch'
    assert report['status']=='ok' and report['success'] and result['success'] and not wrong['success'],'Recorded execution did not pass'
    assert all(report['runtime_checks'].values()),'Runtime validation failed'
    assert all(sha(SRC/name)==digest for name,digest in report['source_sha256'].items()),'Recorded source mismatch'
    dt=report['physics_dt'];assert len(trace)==report.get('steps',report.get('physics_steps'))+1
    assert all(abs(r['time_s']-i*dt)<1e-8 for i,r in enumerate(trace))
    for call in report['inference_calls']:
        index=call['request_index'];folder=run/'exchange'/f'inference_{index:03d}';public=read(folder/'public_input.json')
        expected={'personalized_instruction','image_width','image_height','time_s','robot','previous_skills'}
        if task==18:expected.add('available_skills')
        assert set(public)==expected,'Unexpected information in model input'
        kwargs=dict(image_width=public['image_width'],image_height=public['image_height'],time_s=public['time_s'],previous_skills=public['previous_skills'])
        if task==18:kwargs['available_skills']=public['available_skills']
        prepare=prepare_skill_input if task==111 else prepare_manipulation_input
        assert prepare(public['personalized_instruction'],public['robot'],**kwargs)==public
        action=read(folder/'action.json');validate=validate_skill_action if task==111 else validate_manipulation_action
        assert validate(action,public['image_width'],public['image_height'])==call['action']
        assert sha(folder/'robot_camera.png')==call['image_sha256']
        invocation=read(folder/'invocation.json');assert invocation['model']=='gpt-6-astra' and invocation['returncode']==0
        events=[json.loads(x) for x in (folder/'events.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
        assert any(e['type']=='turn.completed' for e in events)
        assert all(e.get('item',{}).get('type') in {None,'reasoning','agent_message'} for e in events),'Model used a tool'
        sensors=np.load(run/'observations'/f'{index:03d}'/'sensors.npz',allow_pickle=False)
        assert float(sensors['time_s'][0])==public['time_s']==call['simulation_time_s']
        assert np.array_equal(sensors['joint_positions_rad'][0],public['robot']['joint_positions_rad'])
        assert np.array_equal(np.asarray(Image.open(folder/'robot_camera.png')),sensors['rgb']),'Model image differs from sensor evidence'
    video=run/Path(report['video'].get('path',report['video'].get('file',''))).name
    if not video.is_file():video=args.media_dir/f'task{task}_{persona}_full.mp4'
    assert video.is_file() and sha(video)==report['video']['sha256']
    decoder=cv2.VideoCapture(str(video));assert decoder.isOpened()
    fps=decoder.get(cv2.CAP_PROP_FPS);frames=0
    while True:
        ok,rgb=decoder.read()
        if not ok:break
        assert rgb.shape==(1080,1920,3);frames+=1
    decoder.release();assert frames==report['video'].get('frames',report['video'].get('frame_count'))
    timing=[json.loads(x) for x in (run/'camera_timing.jsonl').read_text().splitlines()]
    assert timing and all(x['capture_source']=='fresh_replicator_graph' and x['physics_steps_added_by_capture']==0 and x['dispatcher_compute_after']>x['dispatcher_compute_before'] for x in timing)
    summary={'run':run.name,'task':task,'persona':persona,'success':True,'native_checks':len(result['checks']),
       'runtime_checks':len(report['runtime_checks']),'opposite_persona_success':wrong['success'],'inference_calls':len(report['inference_calls']),
       'model_input_matches_saved_sensors':True,'model_tools_used':False,'recorded_source_hashes_match':True,
       'model_transport':'Codex CLI','video':{'file':video.name,'decoded_frames':frames,'fps':fps,'duration_s':frames/fps,'sha256':sha(video)},
       'initial_trace_state_sha256':hashlib.sha256(json.dumps(trace[0],sort_keys=True).encode()).hexdigest(),'native_metrics':result['metrics']}
    summary.update(source_compatibility=sources.summary())
    print(json.dumps(summary),flush=True);return summary
if __name__=='__main__':
    for run in args.runs:verify(run)
