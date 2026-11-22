"""Native Isaac replay and threshold tuning of a recorded contact experiment.

Physics remains paused. Editing thresholds re-scores measured data; it cannot
modify the recorded execution. Saves are isolated to this experiment folder.
"""
import argparse,json,os,time,copy,gzip,math
from pathlib import Path
from jar_clearance import lid_gap_m
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--output-root',help='Relative root of packaged evidence or runtime recordings');p.add_argument('--headless',action='store_true');p.add_argument('--verify-ui',action='store_true');p.add_argument('--screenshot',type=Path,help='Capture the rendered viewport once for local startup diagnosis');p.add_argument('--kind',choices=['transfer','jar','interaction'],default='transfer');a=p.parse_args()
out=ROOT/(a.output_root or {'jar':'outputs/open_jar_friction','transfer':'outputs/contact_transfer','interaction':'outputs/interaction_review'}[a.kind])/a.tag
def read_record(name):
    path=out/name
    return json.loads(path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix(path.suffix+'.gz').read_bytes()))
r=read_record('verification.json');folder=ROOT/(r.get('scene') or r.get('parameters',{}).get('scene') or f"motion_player/interaction/{r['number']:03d}");spec=json.loads((folder/'scene.json').read_text());trace=read_record('trace.json');frames=read_record('measurements.json');packet=json.loads((folder/'criteria.json').read_text());initial=frames['initial'] if isinstance(frames,dict) else frames[0]
if a.kind=='interaction':
    initial=trace['initial'];frames=trace['frames'];trace=trace['poses']
    for f in trace:f['joint_positions_rad']=f['robot_joint_positions_rad']
assert r['scene_sha256']==__import__('hashlib').sha256((folder/'initial.usda').read_bytes()).hexdigest(),'Scene changed since recording'
import osqp
from isaacsim import SimulationApp
gpu=int(os.getenv('ISAAC_GPU_INDEX','0' if os.name=='nt' else '1'))
print(f'REVIEW_RENDERER gpu={gpu} backend={"dx12" if os.name=="nt" else "vulkan"}',flush=True)
app=SimulationApp({'headless':a.headless,'width':1440,'height':900,'multi_gpu':False,'active_gpu':gpu,'physics_gpu':gpu,'limit_cpu_threads':8,'create_new_stage':False,'extra_args':['--/app/vulkan='+('false' if os.name=='nt' else 'true'),'--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']})
try:
    import omni.usd,omni.timeline,omni.ui as ui
    from pxr import Gf
    from scipy.spatial.transform import Rotation
    from interaction_geometry import joint_graph,forward_kinematics,author_pose
    from interaction_scoring import score
    from isaac_threshold_overlay import ThresholdOverlay
    from interaction_metric_plots import MetricPlots
    import threshold_review
    threshold_review.OUT=out/'review_overrides_object_state_v1'
    ctx=omni.usd.get_context();ctx.open_stage(str(folder/'initial.usda'))
    for _ in range(8):app.update()
    stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer());graph=joint_graph(stage);timeline=omni.timeline.get_timeline_interface();timeline.pause()
    if spec.get('storage'):
        from pxr import UsdGeom
        center=np.mean([v['center'] for v in spec['supports'].values()],axis=0)+[0,0,.08]
        eye=center+graph[0][:3,:3]@np.array([-1.25,.65,.55])
        UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera')).MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse())
    if spec.get('appliance'):
        from pxr import UsdGeom
        center=graph[0][:3,3]+graph[0][:3,:3]@np.array([.27,.20,0]);center[2]=1.04
        eye=center+graph[0][:3,:3]@np.array([1.45,-1.10,.75])
        camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));camera.GetFocalLengthAttr().Set(28.)
        camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse())
    if a.kind=='jar':
        from interaction_scoring import circle_overlap,signal
        wall=stage.GetPrimAtPath('/World/Objects/jar/Part0')
        radius=float(wall.GetAttribute('xformOp:translate').Get()[0])-float(wall.GetAttribute('xformOp:scale').Get()[0])/2
        lid_radius=float(stage.GetPrimAtPath('/World/Objects/lid/Shape').GetAttribute('radius').Get())
        thread=read_record('thread.json');assert len(thread)==len(trace)
        frames=[]
        for f,s in zip(trace,thread):
            assert abs(f['t']-s['t'])<1e-6
            jar,lid=f['objects']['jar'],f['objects']['lid'];q=jar['quaternion_wxyz']
            local=Rotation.from_quat([*q[1:],q[0]]).inv().apply(np.array(lid['position'])-jar['position'])
            aperture=max(0,1-circle_overlap(radius,lid_radius,np.linalg.norm(local[:2]))/(math.pi*radius**2))
            frames.append({'t':f['t'],'measurements':{'thread_engaged':signal(s['engaged'],'1'),'lid_gap':signal(lid_gap_m(spec,jar,lid),'m'),'aperture_fraction':signal(float(aperture),'1')}})
    from object_state_conditions import augment,packet_config
    frames,initial=augment(spec,frames,trace,initial);packet=packet_config(packet,spec)
    from omni.kit.viewport.utility import get_active_viewport
    viewport=get_active_viewport();viewport.camera_path='/World/Camera';viewport.resolution=(800,600)
    playback={'play':False,'origin':0.};scrub=ui.SimpleFloatModel(trace[0]['t'])
    def play():
        if scrub.get_value_as_float()>=trace[-1]['t']-1e-5:scrub.set_value(trace[0]['t'])
        playback.update(play=True,origin=time.monotonic()-scrub.get_value_as_float())
    panel=ThresholdOverlay(stage,timeline,packet,{'object_state_placement':bool(spec['goals'])},controls={'play':play,'pause':lambda:playback.update(play=False)})
    if not a.verify_ui:
        overrides=threshold_review.read_overrides()
        saved=overrides.get('samples',{}).get(packet['sample'])
        if saved and overrides.get('criteria_commit')==packet['criteria_commit']:
            threshold_review.validate_review(panel.row,saved)
            for key,value in saved.get('changes',{}).items():panel.models[key].set_value(value)
            panel.review_window=dict(saved.get('review_window',{}));panel.review_status.set_value(saved.get('status','draft'));panel.notes.set_value(saved.get('notes',''))
            panel.message='Loaded object_state_v1 review from this recording folder.'
    panel.evidence_label.text='OBJECT_STATE_V1. Measured object outcome, not robot joint matching. Recorded PhysX run; Save is isolated in review_overrides_object_state_v1. Legacy result shown separately.'
    plots=MetricPlots(panel,spec);window=ui.Window('Recorded contact execution',width=780,height=95,position_x=20,position_y=320)
    with window.frame,ui.VStack():
        ui.Label('Scrub measured robot/object poses. Mark start/end to inspect a scoring interval.',height=30)
        ui.FloatSlider(model=scrub,min=trace[0]['t'],max=trace[-1]['t'])
    times=np.array([f['t'] for f in trace]);last=-1;updates=0;diagnostic={'scope':'headless widget/API test; screen layout is not visually verified','physics_paused':True,'production_overrides_modified':False}
    def config():return threshold_review.effective_config(panel.row,panel.body()['changes'])
    if a.verify_ui:
        diagnostic['baseline_score']=score(spec,config(),initial,frames)[0]['outcome']
        diagnostic['threshold_controls']=len(panel.models);diagnostic['plots']=len(plots.rows)
        test_key='lid_gap_min_m' if a.kind=='jar' else 'residue_max' if spec.get('cutting_board') else 'rest_speed_max_m_s'
        field=next(k for k in panel.models if k.endswith(test_key));model=panel.models[field];v=model.get_value_as_float();edited=.06 if a.kind=='jar' else .005 if spec.get('cutting_board') else 0.;model.set_value(edited)
        assert abs(panel.body()['changes'][field]-edited)<1e-6
        diagnostic['edited_threshold_score']=score(spec,config(),initial,frames)[0]['outcome'];model.set_value(v)
        panel.review_window.update(start_s=10. if a.kind=='jar' else 3.,end_s=11. if a.kind=='jar' else 4.)
        diagnostic['pre_acquisition_window_score']=score(spec,config(),initial,frames,panel.review_window)[0]['outcome'];panel.review_window.clear()
        expected=r.get('task_outcome',r.get('task_score',{}).get('outcome'))
        complete=r.get('physics_validation')=='PASS';diagnostic['execution_complete']=complete
        diagnostic['legacy_expected_score']=expected
        if complete and diagnostic['baseline_score']=='PASS':assert diagnostic['edited_threshold_score']=='FAIL'
        else:diagnostic['score_flip_test']='NOT_APPLICABLE_FAILED_EXECUTION'
        diagnostic['threshold_rescore']='PASS';panel.save();assert (threshold_review.OUT/'overrides.json').exists()
        diagnostic['isolated_save']='PASS'
        scrub.set_value(trace[-1]['t']);play()
        assert playback['play'] and abs(scrub.get_value_as_float()-trace[0]['t'])<1e-5
        diagnostic['play_at_end_restarts']='PASS'
        playback['origin']-=min(6.,(trace[-1]['t']-trace[0]['t'])*.4)
    print(f'REVIEW_READY kind={a.kind} tag={a.tag} threshold_controls={len(panel.models)}',flush=True)
    while app.is_running() and not panel.finished:
        # Native toolbar Play must start recorded playback, not a new PhysX run.
        if timeline.is_playing():
            play();last=-1;timeline.pause()
        if playback['play']:
            scrub.set_value(min(trace[-1]['t'],playback['origin']*-1+time.monotonic()))
            if scrub.get_value_as_float()>=trace[-1]['t']:playback['play']=False
        idx=int(np.argmin(abs(times-scrub.get_value_as_float())))
        if idx!=last:
            f=trace[idx];author_pose(stage,forward_kinematics(*graph,dict(zip(r['joint_names'],f['joint_positions_rad']))))
            for n,obj in f['objects'].items():
                prim=stage.GetPrimAtPath(spec['objects'][n]['path']);prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*obj['position']));w,x,y,z=obj['quaternion_wxyz'];prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
            if 'head' in f:
                obj=f['head'];prim=stage.GetPrimAtPath('/World/HeadProxy');prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*obj['position']));w,x,y,z=obj['quaternion_wxyz'];prim.GetAttribute('xformOp:orient').Set(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
            timeline.set_current_time(f['t']);last=idx
        app.update();panel.update();configuration=config();plots.update(frames,configuration,panel.review_window)
        if a.screenshot is not None:
            import asyncio
            from omni.kit.viewport.utility import capture_viewport_to_file
            target=a.screenshot.resolve();target.parent.mkdir(parents=True,exist_ok=True)
            async def capture():
                await viewport.wait_for_rendered_frames(4)
                await capture_viewport_to_file(viewport,str(target)).wait_for_result(completion_frames=8)
            task=asyncio.ensure_future(capture());deadline=time.monotonic()+45
            while not task.done():
                app.update()
                if time.monotonic()>deadline:raise RuntimeError('Review viewport capture timed out')
            task.result()
            while not target.exists() and time.monotonic()<deadline:app.update()
            if not target.exists():raise RuntimeError('Review viewport image was not written')
            print('REVIEW_VIEWPORT_CAPTURE '+str(target),flush=True);a.screenshot=None
        result,_,_=score(spec,configuration,initial,frames,panel.review_window);panel.outcome_label.text=('INCOMPLETE; ' if r.get('physics_validation')!='PASS' else '')+'Object state: '+result['outcome']+' | Legacy: '+result.get('legacy_upstream_outcome','?');panel.measurement_label.text='\n'.join(('PASS ' if c['passed'] else 'FAIL ')+c['name'] for c in result['checks']) or result.get('reason','')
        if a.verify_ui:
            if updates==0:
                assert trace[idx]['t']>trace[0]['t']+.1
                delta=float(np.max(np.abs(np.array(trace[idx]['joint_positions_rad'])-trace[0]['joint_positions_rad'])))
                recorded_delta=float(np.max(np.abs(np.array([f['joint_positions_rad'] for f in trace])-trace[0]['joint_positions_rad'])))
                if recorded_delta>1e-5:assert delta>1e-5
                diagnostic['play_advances_recorded_pose']={'status':'PASS','time_s':trace[idx]['t'],'max_joint_delta_rad':delta,'recording_has_joint_motion':recorded_delta>1e-5}
                playback['play']=False
            if updates==2:
                assert playback['play']
                diagnostic['native_toolbar_routes_to_recording']='PASS'
                playback['play']=False
            updates+=1;scrub.set_value(trace[0]['t']+(trace[-1]['t']-trace[0]['t'])*(updates%3)/2)
            if updates==1:timeline.play()
            if updates>=6:
                diagnostic['recorded_scrub']='PASS';diagnostic['status']='PASS';(out/'native_review_validation.json').write_text(json.dumps(diagnostic,indent=2));break
        time.sleep(.02)
except Exception as exc:
    if a.verify_ui:
        diagnostic=globals().get('diagnostic',{});diagnostic.update(status='FAIL',error=repr(exc))
        (out/'native_review_validation.json').write_text(json.dumps(diagnostic,indent=2))
    raise
finally:
    if 'panel' in globals():(out/'review_session.json').write_text(json.dumps({'review_next':bool(panel.finished),'recorded_contact':True,'kind':a.kind}))
    app.close()
