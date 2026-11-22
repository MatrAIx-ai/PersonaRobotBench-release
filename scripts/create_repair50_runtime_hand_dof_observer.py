"""Read runtime articulation model/state without changing controls or physics."""
from pathlib import Path
import argparse,json,hashlib,ast,difflib
p=argparse.ArgumentParser();p.add_argument('--scripts',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
base=a.scripts/'measure_repair50_arctic_source_colliders_fullhands_isaac.py'
target=a.scripts/'measure_repair50_arctic_runtime_dofs_isaac.py'
assert not target.exists() and not a.output.exists()
original=base.read_text();text=original
needle='    SimulationManager._physics_sim_view=view;SimulationManager._simulation_view_created=True;SimulationManager._warmup_needed=False'
assert text.count(needle)==1
block="""
    runtime_views={};runtime_names={};runtime_initial={};runtime_limits={}
    report['runtime_hand_dof_model']={}
    for side in ('left','right'):
        av=view.create_articulation_view(metadata['actor_prim_paths'][side][side+'_hand_C_MC'])
        assert av.count==1 and av.max_dofs==22
        names=list(av.shared_metatype.dof_names)
        assert set(names)=={name for name in finger_references if name.startswith(side+'_')}
        runtime_views[side]=av;runtime_names[side]=names
        runtime_initial[side]=np.asarray(av.get_dof_positions()[0]).copy()
        runtime_limits[side]=np.asarray(av.get_dof_limits()[0]).copy()
        report['runtime_hand_dof_model'][side]={'names':names,'initial_position_rad':runtime_initial[side].tolist(),
            'limits_rad':runtime_limits[side].tolist(),'maximum_velocity_rad_s':np.asarray(av.get_dof_max_velocities()[0]).tolist(),
            'maximum_force_Nm':np.asarray(av.get_dof_max_forces()[0]).tolist(),
            'stiffness_raw_backend':np.asarray(av.get_dof_stiffnesses()[0]).tolist()}
"""
text=text.replace(needle,needle+block)
needle="    trace['all_hand_position_m']=[];trace['all_hand_quaternion_wxyz']=[]"
assert text.count(needle)==1
text=text.replace(needle,needle+"\n    trace['runtime_hand_dof_position_rad']=[];trace['runtime_hand_dof_velocity_rad_s']=[]")
needle="            trace['all_hand_position_m'].append(observed_hand_p.copy());trace['all_hand_quaternion_wxyz'].append(observed_hand_q.copy())"
assert text.count(needle)==1
block="""
            runtime_position={};runtime_velocity={}
            for side,av in runtime_views.items():
                q_runtime=np.asarray(av.get_dof_positions()[0]).copy();v_runtime=np.asarray(av.get_dof_velocities()[0]).copy()
                runtime_position.update(zip(runtime_names[side],q_runtime));runtime_velocity.update(zip(runtime_names[side],v_runtime))
            trace['runtime_hand_dof_position_rad'].append([runtime_position[name] for name in joint_frames])
            trace['runtime_hand_dof_velocity_rad_s'].append([runtime_velocity[name] for name in joint_frames])
"""
text=text.replace(needle,needle+block)
ast.parse(text);target.write_text(text)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a.output.write_text(json.dumps(dict(base_sha256=sha(base),derived_sha256=sha(target),physics_changes=False,
    new_getters_only=True,no_dof_state_or_limit_setters=True,
    patch=''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile=base.name,tofile=target.name))),indent=2))
print(json.dumps(dict(status='READ_ONLY_RUNTIME_HAND_DOF_OBSERVER_DERIVED',sha256=sha(target))))
