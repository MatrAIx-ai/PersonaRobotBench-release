"""Physics component probes with explicit setup assists; NOT robot completion rollouts."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
from scripts.repository_paths import repository_path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=['tabletop_bank_shot','beam_balance_restoration'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();repo=Path(__file__).resolve().parents[2];root=repository_path('tasks/'+a.task, repo)
    a.output.mkdir(parents=True,exist_ok=False)
    sources=[*root.joinpath('config').glob('*.json'),*root.joinpath('scenes').glob('*.usda'),*[repo/n for n in ('scripts/new_interactions/probe_129_130.py','scripts/new_interactions/isaac.py','scripts/new_interactions/logic.py','scripts/new_interactions/scene.py','scripts/task_kit.py','scripts/task_kit_isaac.py','scripts/task_kit_scene.py')]]
    source_hashes={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'active_gpu':0,'physics_gpu':0,'multi_gpu':False})
    task=None
    try:
        import numpy as np,omni.usd,omni.timeline,av
        from PIL import Image
        from isaacsim.core.simulation_manager import SimulationManager as Sim
        from isaacsim.core.rendering_manager import RenderingManager as Render
        from scripts.new_interactions.isaac import InteractionTask
        ctx=omni.usd.get_context();assert ctx.open_stage(str(root/'scenes'/f'{a.task}_g1.usda'))
        ctx.get_stage().SetEditTarget(ctx.get_stage().GetSessionLayer())
        for _ in range(15):app.update()
        task=InteractionTask(root,'A');Sim.setup_simulation(dt=1/120,device='cpu')
        omni.timeline.get_timeline_interface().play();app.update()
        for _ in range(5):Sim.step();Render.render()
        results=[]
        for p in task.logic.personas:
            task.reset(p)
            if a.task=='tabletop_bank_shot':
                velocity=[{'A':0.,'B':-1.2,'C':1.2}[p],1.,0.]
                task.objects['puck'].set_velocities(linear_velocities=[velocity],angular_velocities=[[0.,0.,0.]])
                assist={'kind':'initial_puck_velocity','value':velocity}
            else:
                task.fixture_articulations[task.config['fixtures']['beam']['prim_path']].set_dof_positions([[0.]])
                task.fixture_articulations[task.config['fixtures']['beam']['prim_path']].set_dof_velocities([[0.]])
                goals=task.logic.read_config('reference_goals.json')[p]
                for n,prim in task.objects.items():
                    prim.set_world_poses(positions=[goals[n]['position']],orientations=[[1.,0.,0.,0.]])
                    prim.set_velocities(linear_velocities=[[0.,0.,0.]],angular_velocities=[[0.,0.,0.]])
                assist={'kind':'initialize_level_equilibrium','positions':goals}
            task.record_step(0.)
            if not task.annotators:task.enable_cameras(['/World/Cameras/Overview','/World/Cameras/TopDown'],(960,600))
            frames=[]
            for step in range(601):
                if step:
                    task.before_step(1/120);Sim.step();Render.render();task.record_step(1/120)
                if step%8==0:
                    obs=task.observations();frames.append(obs['cameras']['overview'])
                    if step==0:
                        for cam,img in obs['cameras'].items():Image.fromarray(img).save(a.output/f'{p}_{cam}_initial.png')
            for cam,img in task.observations()['cameras'].items():Image.fromarray(img).save(a.output/f'{p}_{cam}_final.png')
            container=av.open(str(a.output/f'{p}.mp4'),'w');stream=container.add_stream('libx264',rate=15);stream.width=960;stream.height=600;stream.pix_fmt='yuv420p'
            for frame in frames:
                for packet in stream.encode(av.VideoFrame.from_ndarray(frame,format='rgb24')):container.mux(packet)
            for packet in stream.encode():container.mux(packet)
            container.close()
            for name,content in [('trace',task.trace),('contacts',task.contacts)]:
                (a.output/f'{p}_{name}.json.gz').write_bytes(gzip.compress(json.dumps(content).encode(),mtime=0))
            score=task.score();assert not score['success'], 'Assisted component setup must not be a robot task pass'
            if a.task=='tabletop_bank_shot':
                wall_events=[e for e in task.contacts if '/World/Objects/puck' in e['actors'] and any('/World/'+w in e['actors'] for w in ('Left','Right','Front'))]
                target=[e for e in wall_events if '/World/Front' in e['actors']]
                ok=bool(target) and score['checks']['required_bank']
                detail={'wall_contacts':wall_events,'first_target_s':target[0]['time_s'] if target else None}
            else:
                keep='light' if p=='A' else 'heavy'
                ok=score['checks']['both_weights_supported'] and score['checks']['preferred_result'] and score['checks']['settled']
                detail={'beam_angle_range_rad':[min(x['state']['beam']['joint_position'] for x in task.trace),max(x['state']['beam']['joint_position'] for x in task.trace)],'final_beam_angle_rad':task.trace[-1]['state']['beam']['joint_position'],'final_state':task.trace[-1]['state']}
            results.append({'persona':p,'component_pass':bool(ok),'setup_assist':assist,'robot_task_success':score['success'],'checks':score['checks'],**detail})
            print(json.dumps({'persona':p,'component_pass':bool(ok),'robot_task_success':score['success']}),flush=True)
        report={'scope':__doc__,'task_revision':2,'task':a.task,'status':'passed' if all(r['component_pass'] for r in results) else 'failed','cases':results,'source_sha256':source_hashes,'artifacts':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.iterdir() if p.is_file()}}
        (a.output/'component_probe.json').write_text(json.dumps(report,indent=2)+'\n')
    finally:
        if task:task.close()
        app.close()

if __name__=='__main__':main()
