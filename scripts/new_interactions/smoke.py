"""Real Isaac API/reset/contact/RGB smoke; never a completed task demonstration."""
import argparse,hashlib,json,sys,gzip
from pathlib import Path
from scripts.new_interactions.catalog import active_catalogue
from scripts.repository_paths import repository_path

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--task',required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--include-backup',action='store_true',help='Explicitly allow an archived interaction package')
    a=parser.parse_args();repo=Path(__file__).resolve().parents[2]
    allowed={c['scene_name'] for c in active_catalogue()}
    if a.include_backup:
        from scripts.new_interactions.catalog import catalogue
        from scripts.task_registry import BACKUP_TASKS
        backup={folder for _,_,folder in BACKUP_TASKS}
        allowed.update(c['scene_name'] for c in catalogue() if c['scene_name'] in backup)
    if a.task not in allowed:parser.error('Unknown public task; backup packages require --include-backup')
    root=repository_path('tasks/'+a.task, repo)
    if a.output.exists():parser.error('Use a new output directory')
    a.output.mkdir(parents=True)
    files=[repo/n for n in ('scripts/new_interactions/smoke.py','scripts/new_interactions/catalog.py','scripts/new_interactions/isaac.py','scripts/new_interactions/logic.py','scripts/new_interactions/scene.py','scripts/task_kit.py','scripts/task_kit_isaac.py','scripts/task_kit_scene.py')]+list((root/'config').glob('*.json'))+list((root/'scenes').glob('*.usda'))
    source={str(p.relative_to(repo)):digest(p) for p in files}
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'active_gpu':0,'physics_gpu':0,'multi_gpu':False,'width':960,'height':600})
    code=0;task=None
    try:
        import numpy as np,omni.usd,omni.timeline
        from PIL import Image
        from importlib.metadata import version
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.core.rendering_manager import RenderingManager
        from scripts.new_interactions.isaac import InteractionTask,as_numpy
        ctx=omni.usd.get_context();assert ctx.open_stage(str(root/'scenes'/f'{a.task}_g1.usda'))
        ctx.get_stage().SetEditTarget(ctx.get_stage().GetSessionLayer())
        for _ in range(15):app.update()
        task=InteractionTask(root,'A')
        SimulationManager.setup_simulation(dt=1/120,device='cpu');omni.timeline.get_timeline_interface().play();app.update()
        for _ in range(5):SimulationManager.step();RenderingManager.render()
        cases=[];starts=[]
        for persona in ('A','B'):
            task.reset(persona);task.record_step(0.)
            if not task.annotators:task.enable_cameras(['/World/Cameras/Overview'],(960,600))
            obs=task.observations();assert not {'persona','current_user','expected'}&set(obs)
            assert len(obs['robot']['joint_names'])==43 and obs['cameras']['overview'].shape==(600,960,3)
            assert obs['camera_metadata']['overview']['physics_step']==0
            owned=obs['cameras']['overview'];saved=owned.copy();owned[0,0]=255-owned[0,0]
            assert np.array_equal(task.observations()['cameras']['overview'],saved)
            if persona=='A':Image.fromarray(saved).save(a.output/'initial.png')
            starts.append(task.trace[0])
            name='left_shoulder_pitch_joint';index=list(task.robot.dof_names).index(name)
            before=float(as_numpy(task.robot.get_dof_positions())[0,index]);target=before+.08
            task.apply_joint_targets({name:target})
            for step in range(120):
                task.before_step(1/120);SimulationManager.step();RenderingManager.render();task.record_step(1/120)
            final=task.observations();after=float(as_numpy(task.robot.get_dof_positions())[0,index])
            assert abs(after-before)>.025, ('joint did not move',before,after)
            assert task.step_index==120 and len(task.trace)==121 and task.camera_stats['physics_steps_added']==0
            assert all(np.isfinite(o.get('position',[0])).all() for o in task.trace[-1]['state'].values())
            Image.fromarray(final['cameras']['overview']).save(a.output/f'final_{persona}.png')
            scored=task.score();assert not scored['success'],('uncommanded task should not complete',scored)
            for n,data in [('trace',task.trace),('contacts',task.contacts)]:
                (a.output/f'{persona}_{n}.json.gz').write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
            cases.append(dict(persona=persona,robot_joints=43,physics_steps=120,trace_samples=121,
                              commanded_joint=name,initial_joint_rad=before,final_joint_rad=after,
                              camera_stats=dict(task.camera_stats),owned_rgb=True,task_success=scored['success'],score=scored))
        def flat(o):
            if isinstance(o,dict):return [x for k in sorted(o) for x in flat(o[k])]
            if isinstance(o,list):return [x for v in o for x in flat(v)]
            return [float(o)]
        aa,bb=flat(starts[0]['state']),flat(starts[1]['state']);assert len(aa)==len(bb)
        difference=max(abs(x-y) for x,y in zip(aa,bb))
        report=dict(status='passed',task=a.task,simulator_version=version('isaacsim'),physics_device='cpu',gpu='RTX 4090 / index 0',
                    validation='Initial physics, two same-instance resets, robot joint actions, trace, contact interface, RGB and scoring API only',
                    manipulation_completion_validated=False,cases=cases,reset_max_numeric_difference=difference,
                    source_sha256=source,artifacts={p.name:digest(p) for p in a.output.iterdir() if p.is_file()})
        (a.output/'runtime_smoke.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:report[k] for k in ('status','task','manipulation_completion_validated','reset_max_numeric_difference')}),flush=True)
        omni.timeline.get_timeline_interface().pause()
    except BaseException:
        code=1
        import traceback;traceback.print_exc();raise
    finally:
        if task:task.close()
        app.close(exit_code=code)
if __name__=='__main__':main()
