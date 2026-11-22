"""Isaac Sim physical runner. Identity-only policy input; privileged scoring stays outside policy API."""
import argparse
import json
from pathlib import Path
import task_logic as logic

def main():
    p=argparse.ArgumentParser();p.add_argument('--persona',choices=['A','B'],default='A');p.add_argument('--initial-layout',choices=['initial','A','B'],default='initial');p.add_argument('--headless',action='store_true');p.add_argument('--steps',type=int,default=600);p.add_argument('--report');p.add_argument('--capture');p.add_argument('--policy');p.add_argument('--build',action='store_true');p.add_argument('--inspect',action='store_true');p.add_argument('--gpu',type=int,default=0)
    args=p.parse_args()
    if args.steps<1:p.error('--steps must be positive')
    if args.policy and args.initial_layout!='initial':p.error('Policy episodes must start from the common initial scene')
    from isaacsim import SimulationApp
    import faulthandler
    faulthandler.enable()
    faulthandler.dump_traceback_later(120,repeat=True)
    app=SimulationApp({'headless':args.headless,'width':1440,'height':1000,'active_gpu':args.gpu,'physics_gpu':args.gpu,'multi_gpu':False,'limit_cpu_threads':8,'create_new_stage':False,'disable_viewport_updates':args.headless})
    try:
        if args.build:
            import build_scene
            build_scene.build()
        import numpy as np
        import omni.usd
        from pxr import Usd,UsdPhysics
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim,Articulation
        from isaacsim.core.utils.types import ArticulationAction
        cfg=logic.CONFIG;dt=cfg['physics_dt'];root=logic.ROOT
        filename='supply_rack_g1.usda' if args.initial_layout=='initial' else f'goal_{args.initial_layout}.usda'
        scene=root/'scenes'/filename
        print('Opening',scene,flush=True)
        if not omni.usd.get_context().open_stage(str(scene)):raise RuntimeError('Unable to open scene')
        print('Stage opened; initializing renderer',flush=True)
        for _ in range(5):app.update()
        stage=omni.usd.get_context().get_stage()
        if hasattr(stage,'GetCompositionErrors') and stage.GetCompositionErrors():raise RuntimeError(str(stage.GetCompositionErrors()))
        stage.SetEditTarget(stage.GetSessionLayer())
        joints=[x for x in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if x.IsA(UsdPhysics.RevoluteJoint)]
        if len(joints)!=43:raise RuntimeError(f'Expected 43 robot joints, found {len(joints)}')
        world=World(physics_dt=dt,rendering_dt=dt,stage_units_in_meters=1,device='cpu')
        robot=world.scene.add(Articulation('/World/Robot',name='robot'))
        bodies={n:world.scene.add(RigidPrim(c['prim_path'],name=n,track_contact_forces=True,
                 contact_filter_prim_paths_expr=[f'/World/Rack/Shelf{i}' for i in range(4)],max_contact_count=1024)) for n,c in cfg['objects'].items()}
        hands=None
        if args.policy:
            hand_paths=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.RigidBodyAPI) and '_hand_' in p.GetName()]
            hands=world.scene.add(RigidPrim('/World/Robot/.*_hand/.*_link',name='hand_diagnostics',reset_xform_properties=False,track_contact_forces=True,
                contact_filter_prim_paths_expr=[c['prim_path'] for c in cfg['objects'].values()],max_contact_count=4096))
            hand_paths=list(hands.prim_paths)
        print('Initializing physics',flush=True)
        world.reset()
        print('Physics ready',flush=True)
        import re
        names=list(robot.dof_names);home=logic.read_config('robot.json')['home_joint_positions_rad']
        positions=np.array([[next((v for k,v in home.items() if re.fullmatch(k,n)),0.) for n in names]],dtype=np.float32)
        robot.set_joint_positions(positions);robot.set_joint_velocities(np.zeros_like(positions));robot.set_joint_position_targets(positions)
        elapsed={n:0. for n in bodies}
        def sample():
            state={}
            for n,b in bodies.items():
                pos,q=b.get_world_poses();v,w=b.get_velocities()[0,:3],b.get_velocities()[0,3:]
                forces=b.get_contact_force_matrix(dt=dt)
                contacts=(np.linalg.norm(forces[0],axis=-1)>.01).tolist()
                if len(contacts)!=4:raise RuntimeError(f'Expected four contact filters, got {np.shape(forces)}')
                quiet=np.linalg.norm(v)<cfg['scoring']['linear_speed_max_m_s'] and np.linalg.norm(w)<cfg['scoring']['angular_speed_max_rad_s']
                elapsed[n]=elapsed[n]+dt if quiet and any(contacts) else 0.
                state[n]={'position':pos[0].tolist(),'orientation_wxyz':q[0].tolist(),'linear_velocity':v.tolist(),'angular_velocity':w.tolist(),'rest_duration_s':elapsed[n],'shelf_contacts':contacts}
            return state
        def observation(state):
            # Only poses/velocities and robot state accompany the user label.
            public={n:{k:v for k,v in s.items() if k in ('position','orientation_wxyz','linear_velocity','angular_velocity')} for n,s in state.items()}
            obs=logic.make_observation(public,args.persona)
            obs['robot']={'joint_names':names,'joint_positions_rad':robot.get_joint_positions()[0].tolist(),'joint_velocities_rad_s':robot.get_joint_velocities()[0].tolist()}
            return obs
        policy=None
        if args.policy:
            import importlib
            module,factory=args.policy.split(':',1)
            # Never pass task adapter, scorer configuration or reference state to policy factory.
            policy=getattr(importlib.import_module(module),factory)({'joint_names':names,'physics_dt':dt})
        state=sample();initial_obs=observation(state);attempts=0;done=False;trace=[]
        max_hand_force={n:0. for n in bodies};max_lift={n:0. for n in bodies};max_displacement={n:0. for n in bodies}
        def record(step):
            hp,hq=hands.get_world_poses();force=hands.get_contact_force_matrix(dt=dt)
            contact=np.linalg.norm(force,axis=-1).sum(axis=0)
            for i,n in enumerate(bodies):
                max_hand_force[n]=max(max_hand_force[n],float(contact[i]))
                delta=np.array(state[n]['position'])-initial_obs['objects'][n]['position']
                max_lift[n]=max(max_lift[n],float(delta[2]));max_displacement[n]=max(max_displacement[n],float(np.linalg.norm(delta)))
            if step%12==0:
                d=policy.diagnostics() if hasattr(policy,'diagnostics') else {}
                trace.append({'step':step,'phase':d.get('phase'),'object':d.get('object'),'joint_positions_rad':robot.get_joint_positions()[0].tolist(),
                    'hand_positions':hp.tolist(),'hand_orientations_wxyz':hq.tolist(),'hand_object_contact_force_norms_N':contact.tolist(),
                    'object_positions':{n:s['position'] for n,s in state.items()}})
        if hands is not None:record(0)
        for step in range(args.steps):
            if policy and not done:
                attempts+=1;action=policy.step(observation(state),dt) or {};targets=action.get('joint_targets_rad',{})
                if set(targets)-set(names):raise ValueError('Unknown joint')
                if not all(np.isfinite(float(v)) for v in targets.values()):raise ValueError('Nonfinite joint target')
                if targets:robot.set_joint_position_targets(np.array([list(targets.values())],dtype=np.float32),joint_indices=[names.index(n) for n in targets])
                done=bool(action.get('done',False))
            world.step(render=not args.headless and step%4==0);state=sample()
            if hands is not None:record(step+1)
            if (step+1)%120==0:print('Physics step',step+1,flush=True)
        results={}
        for persona in ('A','B'):
            target=logic.read_config('personas.json')[persona]['target_shelf_z_m'];index=cfg['rack']['shelf_heights'].index(target)
            scored={n:{**s,'target_shelf_contact':s['shelf_contacts'][index]} for n,s in state.items()}
            results[persona]=logic.evaluate(scored,persona)
        import importlib.metadata,hashlib
        result={'layout':args.initial_layout,'persona':args.persona,'success':results[args.persona]['success'],'scores':results,'final_object_state':state,'initial_observation':initial_obs,
                'robot_world_pose':[x.tolist() for x in robot.get_world_poses()],
                'robot_joint_positions':robot.get_joint_positions().tolist(),
                'physics_steps':args.steps,'physics_dt':dt,'isaacsim_version':importlib.metadata.version('isaacsim'),'scene_sha256':hashlib.sha256(scene.read_bytes()).hexdigest(),
                'robot_joint_count':len(joints),'provenance':{'kind':'policy_execution' if policy else 'reference_fixture' if args.initial_layout!='initial' else 'no_policy_simulation','policy':args.policy,'policy_steps_executed':attempts,'started_from_initial':args.initial_layout=='initial'},'note':'Reference layouts are direct placements, not manipulation demonstrations.'}
        if hands is not None:
            result['manipulation_diagnostics']={'hand_paths':hand_paths,'object_order':list(bodies),'max_hand_contact_force_N':max_hand_force,'max_upward_displacement_m':max_lift,'max_displacement_m':max_displacement,
                'policy_diagnostics':policy.diagnostics() if hasattr(policy,'diagnostics') else None,'trace':trace}
        if args.report:
            out=Path(args.report);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n')
        if args.capture:
            import omni.replicator.core as rep
            writer=rep.WriterRegistry.get('BasicWriter');writer.initialize(output_dir=str(Path(args.capture).resolve()),rgb=True)
            product=rep.create.render_product('/World/Cameras/Overview',(1440,1000));writer.attach(product)
            for _ in range(16):rep.orchestrator.step(rt_subframes=4,pause_timeline=True)
            rep.orchestrator.wait_until_complete();writer.detach();product.destroy()
        print(json.dumps({'layout':args.initial_layout,'scores':{p:r['status'] for p,r in results.items()}},indent=2),flush=True)
        if args.inspect and not args.headless:
            while app.is_running():app.update()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        app.close()
if __name__=='__main__':main()
