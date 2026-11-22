"""Record a native-contact beverage episode in an existing Isaac Sim installation.

Only G1 joint drive targets are commanded after the initial snapshot. Physics,
contacts and images are measured by the recorder, not supplied by the policy.
"""
from __future__ import annotations
import argparse
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parent
REPO = ROOT.parent.parent
sys.path[:0]=[str(ROOT),str(REPO),str(ROOT.parent)]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_manifest():
    paths=list(ROOT.glob('*.py'))+list((ROOT/'_support').glob('*.py'))
    paths+=list((ROOT/'config').glob('*.json'))+list((ROOT/'scenes').glob('*.usda'))
    paths+=list((ROOT/'tests').glob('*.py'))
    paths += [p for p in (ROOT/'assets').rglob('*') if p.is_file()]
    paths += [REPO/'home_backgrounds/beverage_selection_home_initial.usda']
    paths += [p for p in (REPO/'home_backgrounds/textures').rglob('*') if p.is_file()]
    paths+=[REPO/'scripts/persona_task_logic.py',REPO/'scripts/persona_scene_builder.py']
    return {str(p.relative_to(REPO)):sha256(p) for p in sorted(set(paths))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--persona',choices=['A','B'],default='A')
    parser.add_argument('--control',choices=['baseline','wrong_drink','noop','drop'],default='baseline')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--max-steps',type=int,default=15000)
    parser.add_argument('--video',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--width',type=int,default=1920)
    parser.add_argument('--height',type=int,default=1080)
    parser.add_argument('--scene',choices=['home','task'],default='home')
    parser.add_argument('--render-every',type=int,default=6)
    args=parser.parse_args()
    if min(args.max_steps,args.width,args.height,args.render_every)<1 or args.width%2 or args.height%2:
        parser.error('Positive settings and even image dimensions required')
    out=args.out.resolve()
    if out.exists() and any(p.name!='launch.log' for p in out.iterdir()):
        parser.error('Use a fresh output directory')
    out.mkdir(parents=True,exist_ok=True)
    ffmpeg=shutil.which('ffmpeg') if args.video else None
    if args.video and ffmpeg is None:
        parser.error('Video requested but ffmpeg is not installed; use an existing encoder or --no-video')
    sources=source_manifest();video=None;video_log=None;sim=None;task=None
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'width':args.width,'height':args.height,
                       'renderer':'RayTracedLighting','enable_crashreporter':False})
    try:
        import numpy as np
        import carb
        import omni.usd
        import omni.graph.core as og
        import omni.replicator.core as rep
        from PIL import Image
        from isaacsim.core.api import SimulationContext
        from isaacsim.core.simulation_manager import SimulationManager
        from beverage_selection._support.scene_setup import configure_stage
        from beverage_selection._support.kinematics import USDJointKinematics
        from beverage_selection.native_policy import NativeGraspPolicy
        from isaac_task import PersonalizedTask,as_numpy
        from task_logic import CONFIG
        np.random.seed(args.seed)
        context=omni.usd.get_context()
        if not context.open_stage(str(REPO/'home_backgrounds/beverage_selection_home_initial.usda' if args.scene=='home' else ROOT/'scenes/beverage_selection_g1.usda')):
            raise RuntimeError('Scene failed to load')
        for _ in range(10):app.update()
        stage=context.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        required=['/World/Robot/pelvis','/World/PhysicsScene']+[v['prim_path'] for v in CONFIG['objects'].values()]
        if any(not stage.GetPrimAtPath(path).IsValid() for path in required):
            raise RuntimeError('Scene is missing required robot, physics, or bottle prims')
        configure_stage(stage)
        kinematics=USDJointKinematics(stage)
        limits={n:(j.lower,j.upper) for n,j in kinematics.by_name.items() if j.movable}
        rep.orchestrator.set_capture_on_play(False)
        product=rep.create.render_product('/World/Cameras/Overview',(args.width,args.height))
        rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach(product)
        dt=CONFIG['physics_dt']
        sim=SimulationContext(physics_dt=dt,rendering_dt=dt,stage_units_in_meters=1.,
                             physics_prim_path='/World/PhysicsScene',backend='numpy',device='cpu')
        sim.initialize_physics();sim.play()
        for _ in range(5):sim.step(render=True)
        task=PersonalizedTask(args.persona);task.reset()
        home_contacts=[]
        for warm in range(60):
            task.ledger.begin_step(warm-60,dt);task.contact_audit.begin('reset_settle',warm-60)
            sim.step(render=True)
            if warm>=48:
                home_contacts.extend(e for e in task.contact_audit.current if not ('/World/Floor' in e['actors'] and any(p.endswith('_ankle_roll_link') for p in e['actors'])))
        task.record_step(0.)
        task.trace[0]['physics_time_s']=0.
        from pxr import Usd, UsdPhysics, UsdGeom, PhysxSchema
        articulation_roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        scene_configuration = {
            'scene':str(stage.GetRootLayer().realPath),
            'reference_preview':'home_backgrounds/previews/4k/beverage_selection_initial.jpg',
            'robot_mount':CONFIG['robot_mount'],
            'camera':{'path':'/World/Cameras/Overview','resolution':[args.width,args.height],
                      'focal_length_mm':UsdGeom.Camera(stage.GetPrimAtPath('/World/Cameras/Overview')).GetFocalLengthAttr().Get()},
            'articulation_roots':[{'path':str(p.GetPath()),'self_collisions':bool(PhysxSchema.PhysxArticulationAPI(p).GetEnabledSelfCollisionsAttr().Get())} for p in articulation_roots],
            'wrapped_articulation_paths':[str(p.GetPath()) for p in task.robot.prims],
            'wrapped_self_collision_flags':as_numpy(task.robot.get_enabled_self_collisions()).tolist(),
            'home_colliders':[str(p.GetPath()) for p in stage.Traverse() if str(p.GetPath()).startswith('/World/HomeSet/') and p.HasAPI(UsdPhysics.CollisionAPI)],
            'home_visual_exceptions':['OakFloor (original physical floor retained)','GardenThroughWindow (distant image)'],
        }
        initial=copy.deepcopy(task.trace[0])
        initial['robot_joint_names']=list(task.robot.dof_names)
        policy=NativeGraspPolicy(task,args.control)
        captures=[];capture_checks={'physics_steps_added':0,'fresh_graph_every_capture':True}
        frames_changed=False;previous_frame=None
        def capture():
            nonlocal previous_frame,frames_changed
            before_steps=sim.current_time_step_index;before_time=sim.current_time
            dispatcher=og.get_node_by_path('/Render/PostProcess/SDGPipeline/PostProcessDispatcher')
            before_compute=dispatcher.get_compute_count() if dispatcher else None
            settings=carb.settings.get_settings();playing=settings.get_as_bool('/app/player/playSimulations')
            try:
                settings.set_bool('/app/player/playSimulations',False)
                rep.orchestrator.step(rt_subframes=1,delta_time=0.,pause_timeline=False,wait_for_render=True)
            finally:
                settings.set_bool('/app/player/playSimulations',playing)
            added=sim.current_time_step_index-before_steps
            capture_checks['physics_steps_added']+=added
            if added or abs(sim.current_time-before_time)>1e-9:
                raise RuntimeError('Rendering advanced physics')
            dispatcher=og.get_node_by_path('/Render/PostProcess/SDGPipeline/PostProcessDispatcher')
            fresh=bool(dispatcher and dispatcher.get_compute_count()>(before_compute or 0))
            capture_checks['fresh_graph_every_capture'] &= fresh
            if not fresh:raise RuntimeError('Camera returned a stale render graph')
            frame=np.asarray(rgb.get_data())
            if frame.ndim!=3 or frame.shape[:2]!=(args.height,args.width):raise RuntimeError('Missing RGB frame')
            frame=frame[...,:3].astype(np.uint8).copy()
            if previous_frame is not None:frames_changed |= bool(np.any(previous_frame!=frame))
            previous_frame=frame.copy();task.camera_frame=frame;task.camera_step=task.step_index
            captures.append({'frame':len(captures),'physics_step':task.step_index,'time_s':task.step_index*dt,
                             'sha256':hashlib.sha256(frame.tobytes()).hexdigest()})
            return frame
        first=capture();Image.fromarray(first).save(out/'initial.png')
        if args.video:
            video_log=open(out/'encoder.log','wb')
            video=subprocess.Popen([ffmpeg,'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
                '-s',f'{args.width}x{args.height}','-r',str(1/(dt*args.render_every)),'-i','-',
                '-an','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'rollout.mp4')],
                stdin=subprocess.PIPE,stderr=video_log)
            video.stdin.write(first.tobytes())
        commands=[];done=False;last_phase=None;max_target_violation=0.;max_measured_violation=0.
        peak_z=initial['objects'][policy.selected]['position'][2]
        physics_start=sim.current_time_step_index
        physics_start_time=sim.current_time
        clock_deltas=[]
        sim.add_physics_callback('beverage_recording_clock',lambda step_size: clock_deltas.append(float(step_size)))
        for step in range(args.max_steps):
            action=policy.step(task.observations(),dt)
            phase=action['phase'];task.phase=phase
            target=action.get('joint_targets_rad',{})
            for n,v in target.items():
                if n not in limits or not np.isfinite(v):raise ValueError('Invalid command')
                lo,hi=limits[n];max_target_violation=max(max_target_violation,lo-v,v-hi)
            if max_target_violation>1e-5:raise ValueError('Target exceeded vendor limit')
            task.apply_joint_targets(target);task.before_step(dt)
            sim.step(render=False);task.record_step(dt)
            task.trace[-1]['physics_time_s']=sim.current_time-physics_start_time
            commands.append({'step':step,'phase':phase,'joint_targets_rad':target})
            for n,v in task.trace[-1]['joints'].items():
                lo,hi=limits[n];max_measured_violation=max(max_measured_violation,lo-v,v-hi)
            if phase!=last_phase:
                print('BEVERAGE_PHASE',phase,'step',step,'bottle',task.trace[-1]['objects'][policy.selected]['position'],flush=True)
                last_phase=phase
            done=bool(action.get('done'))
            if task.step_index%args.render_every==0 or done:
                frame=capture()
                if video:video.stdin.write(frame.tobytes())
                z=task.trace[-1]['objects'][policy.selected]['position'][2]
                if z>peak_z:
                    peak_z=z;Image.fromarray(frame).save(out/'peak.png')
            if done:break
        final=capture();Image.fromarray(final).save(out/'final.png')
        if video:
            video.stdin.close();video.wait(timeout=60)
            if video.returncode:raise RuntimeError('Video encoder failed')
            video=None;video_log.close();video_log=None
        positions, orientations=task.robot_links.get_world_poses()
        task.trace[-1]['link_poses']={path:{'position':pos.tolist(),'orientation_wxyz':rot.tolist()}
                                   for path,pos,rot in zip(task.robot.link_paths[0],as_numpy(positions),as_numpy(orientations))}
        result=task.score()
        from beverage_selection.motion_quality import assess
        result['motion_quality']=assess(task.trace,commands,args.control,dt)
        records={'trace.json.gz':task.trace,'contact_events.json.gz':task.ledger.events,
                 'global_contacts.json.gz':task.contact_audit.events,'commands.json.gz':commands,
                 'physics_clock.json.gz':clock_deltas}
        for name,data in records.items():
            with gzip.open(out/name,'wt') as f:json.dump(data,f,separators=(',',':'),allow_nan=False)
        integrity={'initial_home_clear_of_contacts':not home_contacts,
                   'source_files_unchanged':sources==source_manifest(),
                   'exact_physics_step_count':sim.current_time_step_index-physics_start==task.step_index,
                   'exact_physics_duration':abs(sim.current_time-physics_start_time-sum(clock_deltas))<1e-8,
                   'physics_callbacks_match_samples':len(clock_deltas)==task.step_index,
                   'configured_timestep_matches_callbacks':bool(clock_deltas) and max(abs(v-dt) for v in clock_deltas)<1e-9,
                   'rendering_did_not_advance_physics':capture_checks['physics_steps_added']==0,
                   'fresh_camera_frames':capture_checks['fresh_graph_every_capture'],
                   'robot_targets_within_vendor_limits':max_target_violation<=1e-5,
                   'robot_measured_limits_within_1mrad':max_measured_violation<=.001,
                   'no_unexpected_robot_contacts':not any(r['unexpected_contacts'] for r in task.trace),
                   'policy_completed':done,
                   'explicit_self_collision_enabled':bool(articulation_roots) and all(v['self_collisions'] for v in scene_configuration['articulation_roots']),
                   'furnished_colliders_present':args.scene!='home' or len(scene_configuration['home_colliders'])>0}
        result.update({'runtime_status':'COMPLETED','task':'beverage_selection','persona':args.persona,
            'scene':args.scene,'control':args.control,'seed':args.seed,'simulator':'Isaac Sim 5.1','physics_dt':dt,
            'physics_steps':task.step_index,
            'clock':{'measured_duration_s':sim.current_time-physics_start_time,
                     'callback_duration_s':sum(clock_deltas),
                     'nominal_duration_s':task.step_index*dt,
                     'callback_dt_min_s':min(clock_deltas),'callback_dt_max_s':max(clock_deltas)},
            'robot_joint_count':len(task.robot.dof_names),'scene_configuration':scene_configuration,
            'initial_state':initial,'runtime_integrity':integrity,'capture_diagnostics':capture_checks,
            'rendered_motion_visible':frames_changed,'max_measured_limit_violation_rad':max_measured_violation,
            'source_sha256':sources,'contact_summary':task.ledger.report(),
            'global_contact_summary':task.contact_audit.summary,'phase_history':policy.phase_history,
            'ik_reports':policy.ik_reports,'frames':captures,
            'scope':'Fixed-base G1, privileged-state IK and native friction grasp; no assistance, attachment, object pose writes, learned policy, or geometry randomization.',
            'verified_success':bool(result['success'] and all(integrity.values()))})
        result['artifact_sha256']={p.name:sha256(p) for p in out.iterdir() if p.suffix in ('.gz','.png','.mp4')}
        (out/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print('BEVERAGE_RESULT',json.dumps({k:result[k] for k in ('success','verified_success','metrics','runtime_integrity')}),flush=True)
    except Exception as exc:
        if task is not None:
            with gzip.open(out/'partial_trace.json.gz','wt') as f:json.dump(task.trace,f,allow_nan=False)
        (out/'failure.json').write_text(json.dumps({'runtime_status':'FAILED','error':str(exc),
            'traceback':traceback.format_exc(),'source_sha256':sources},indent=2)+'\n')
        traceback.print_exc()
        raise
    finally:
        if video is not None:
            if video.stdin:video.stdin.close()
            video.wait(timeout=60)
        if video_log:video_log.close()
        if sim:sim.stop()
        app.close()

if __name__=='__main__':main()
