"""Synthetic contact unit probes, never source-motion or task-success evidence."""
import argparse,json,os,socket
from pathlib import Path
import numpy as np
from isaacsim import SimulationApp
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
app=SimulationApp({'headless':True,'multi_gpu':False,'active_gpu':int(os.environ.get('ISAAC_GPU_INDEX','1')),
                  'physics_gpu':int(os.environ.get('ISAAC_GPU_INDEX','1')),'limit_cpu_threads':4})
try:
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation,RigidPrim
    from pxr import UsdPhysics
    root=Path(__file__).resolve().parents[1];rows=[]
    for group,ball,position,velocity,prefix in [
        ('shoot_at_basket','basketball',[2.3,0,2.85],[1.,0,0,0,0,0],'Net'),
        ('tennis_bat_swing','tennis_ball',[.60,.13,.93],[0,0,0,0,0,0],'String')]:
        World.clear_instance();omni.usd.get_context().open_stage(str(root/f'motion_player/task_models/groups/{group}/initial.usda'))
        for _ in range(5):app.update()
        stage=omni.usd.get_context().get_stage()
        targets=[str(v.GetPath()) for v in stage.Traverse() if v.GetName().startswith(prefix)]
        assert targets and all(UsdPhysics.CollisionAPI(stage.GetPrimAtPath(v)).GetCollisionEnabledAttr().Get() for v in targets)
        world=World(physics_dt=1/480,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
        robot=world.scene.add(Articulation('/World/Robot',name='robot'))
        probe=world.scene.add(RigidPrim('/World/Objects/'+ball,name='probe',reset_xform_properties=False,
            track_contact_forces=True,contact_filter_prim_paths_expr=targets,max_contact_count=32768))
        world.reset();q=robot.get_joint_positions();robot.set_joint_position_targets(q)
        probe.set_world_poses(positions=np.asarray([position],np.float32));probe.set_velocities(np.asarray([velocity],np.float32))
        forces=[]
        for step in range(240):
            world.step(render=False)
            forces.append(float(np.linalg.norm(probe.get_contact_force_matrix(dt=1/480),axis=-1).sum()))
        peak=max(forces);assert np.isfinite(peak) and peak>1e-3,(group,peak)
        rows.append({'group':group,'status':'PASS','target_shapes':targets,'peak_target_contact_N':peak,
                     'initial_ball_position_m':position,'initial_ball_velocity':velocity,'steps':240,
                     'scope':'Synthetic unit contact probe, not a source demonstration or successful task'})
        world.stop();World.clear_instance();omni.usd.get_context().close_stage()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps({'host':socket.gethostname(),'status':'PASS','samples':rows},indent=2)+'\n')
finally:app.close()
