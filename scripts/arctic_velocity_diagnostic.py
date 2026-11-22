"""Bounded zero-model synchronized velocity diagnostic; never a new Astra result."""
from collections import deque
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from persona_robot_bench.external_controller import _validate,ControllerError
from arctic_autonomous_policy import response_schema
from arctic_trace_io import open_trace


def load_action_replay(path,workspace_limit):
    """Freeze previously executed motor actions, not human/source trajectories."""
    path=Path(path).resolve();raw=path.read_bytes();events=json.loads(raw)
    if not isinstance(events,list) or not 1<=len(events)<=12:raise ValueError('Diagnostic requires1–12 recorded actions')
    schema=response_schema(workspace_limit)['properties']['steps']['items']['properties']['action']
    actions=[];duration=1.
    for index,event in enumerate(events):
        if not isinstance(event,dict) or event.get('index')!=index:raise ValueError('Recorded diagnostic action order is invalid')
        action=event['action']
        try:_validate(action,schema,'diagnostic.action')
        except ControllerError as error:raise ValueError('Recorded diagnostic action violates the motor skill schema') from error
        if action['skill']=='done' and index!=len(events)-1:raise ValueError('done must terminate the recorded replay')
        duration+=2. if action['skill']=='done' else action.get('duration_s',0.)
        actions.append(copy.deepcopy(action))
    if actions[-1]['skill']!='done' or duration>45.:raise ValueError('Bounded diagnostic requires terminal done and at most45 simulation seconds')
    return {'source_file':str(path),'source_sha256':hashlib.sha256(raw).hexdigest(),
            'scope':'RECORDED_MOTOR_ACTION_REPLAY_DIAGNOSTIC_ZERO_NEW_MODEL_CALLS',
            'actions':actions,'expected_total_sim_seconds':duration}


class VelocitySeries:
    """Aggregate every240Hz sample and retain only a fixed final4-second detail."""
    def __init__(self,path,dt,tail_seconds=4.):
        self.path=Path(path);self.dt=dt;self.capacity=math.ceil(tail_seconds/dt)+1
        self.tail=deque(maxlen=self.capacity);self.previous=None;self.count=0;self.phases={}

    def append(self,frame):
        if not math.isfinite(frame['t']) or frame['physics_step_index']!=self.count+1:
            raise ValueError('Diagnostic did not observe every actual commanded step')
        if self.previous is not None and abs(frame['t']-self.previous['t']-self.dt)>1e-7:
            raise ValueError('Diagnostic actual clock is not one physics step')
        json.dumps(frame,allow_nan=False)
        delta=self._delta(self.previous,frame) if self.previous else {}
        phase=self.phases.setdefault(frame['phase'],{'samples':0,'maxima':{}});phase['samples']+=1
        for key,value in delta.items():phase['maxima'][key]=max(phase['maxima'].get(key,0.),value)
        self.tail.append(frame);self.previous=frame;self.count+=1

    @staticmethod
    def _delta(before,after):
        dt=after['t']-before['t'];result={}
        for role,body in after['bodies'].items():
            old=before['bodies'][role];velocity=np.asarray(body['velocity_world_COM'])
            fd=(np.asarray(body['COM_world_m'])-old['COM_world_m'])/dt
            qa=Rotation.from_quat(old['quaternion_wxyz'],scalar_first=True)
            qb=Rotation.from_quat(body['quaternion_wxyz'],scalar_first=True)
            angular=(qb*qa.inv()).as_rotvec()/dt
            result[role+':COM_speed_reported_m_s']=float(np.linalg.norm(velocity[:3]))
            result[role+':COM_speed_pose_FD_m_s']=float(np.linalg.norm(fd))
            result[role+':COM_velocity_disagreement_m_s']=float(np.linalg.norm(velocity[:3]-fd))
            result[role+':angular_speed_reported_rad_s']=float(np.linalg.norm(velocity[3:]))
            result[role+':angular_speed_pose_FD_rad_s']=float(np.linalg.norm(angular))
            result[role+':angular_velocity_disagreement_rad_s']=float(np.linalg.norm(velocity[3:]-angular))
            result[role+':rigid_vs_articulation_twist_error']=float(np.max(np.abs(velocity-np.asarray(body['articulation_velocity_world_COM']))))
            result[role+':rigid_vs_articulation_position_error_m']=float(np.linalg.norm(np.asarray(body['position_m'])-body['articulation_position_m']))
            art=Rotation.from_quat(body['articulation_quaternion_wxyz'],scalar_first=True)
            result[role+':rigid_vs_articulation_angle_error_rad']=float((qb*art.inv()).magnitude())
        for role,art in after['articulations'].items():
            old=before['articulations'][role];fd=(np.asarray(art['dof_positions'])-old['dof_positions'])/dt
            result[role+':DOF_velocity_disagreement_max']=float(np.max(np.abs(np.asarray(art['dof_velocities'])-fd)))
        for role in ['selected','opposing']:
            result[role+':contact_slip_m_s']=after['contact_patches'][role]['slip_speed_m_s']
        return result

    def finish(self):
        tail=list(self.tail);maxima={}
        for a,b in zip(tail,tail[1:]):
            for key,value in self._delta(a,b).items():maxima[key]=max(maxima.get(key,0.),value)
        with open_trace(self.path,'xt') as stream:
            for frame in tail:stream.write(json.dumps(frame,allow_nan=False)+'\n')
        summary={'scope':'SYNCHRONIZED_PHYSICS_STEP_DIAGNOSTIC_NOT_TASK_OR_ASTRA_SUCCESS',
            'sample_count':self.count,'physics_step_s':self.dt,'all_physics_steps_observed':True,
            'phase_aggregates':self.phases,'fixed_tail_count':len(tail),
            'fixed_tail_time_s':[tail[0]['t'],tail[-1]['t']],'fixed_tail_maxima':maxima,
            'detail_file':self.path.name,'detail_sha256':hashlib.sha256(self.path.read_bytes()).hexdigest(),
            'limits':['Pose finite differences are diagnostic comparisons, not a replacement slip score.',
                'Recorded action replay is a zero-model physical diagnostic, never genuine new inference.']}
        self.path.with_name('velocity_diagnostic_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        return summary


class RuntimeReadback:
    """Same-post-step public tensor reads; no stepping or state/control writes."""
    def __init__(self,manager,stage,bodies,robot,passive_object,contacts,spec,body_paths,dt,
                 world_com,contact_patch,velocity_matrix):
        from isaacsim.core.experimental.utils import backend as backend_utils
        from pxr import PhysxSchema
        self.backend=backend_utils;self.bodies=bodies;self.robot=robot;self.passive=passive_object
        self.contacts=contacts;self.spec=spec;self.dt=dt;self.world_com=world_com
        self.contact_patch=contact_patch;self.velocity_matrix=velocity_matrix
        self.roles={'selected':spec['contact_body'],'opposing':spec['thumb_contact_body'],
                    'palm':spec['palm_body'],'base':spec['object_bodies'][0],'cap':spec['object_bodies'][1]}
        self.roles_list=list(self.roles);self.indices=[body_paths.index(self.roles[r]) for r in self.roles_list]
        self.views={};self.link_lookup={};art_report={}
        simulation=manager.get_physics_simulation_view()
        if simulation is None:raise RuntimeError('Diagnostic requires an actual public physics tensor view')
        for role,wrapper in [('robot',robot),('object',passive_object)]:
            root=str(wrapper.prims[0].GetPath());view=simulation.create_articulation_view(root)
            if view is None or view.count!=1:raise RuntimeError('Exact diagnostic articulation view is unavailable')
            self.views[role]=view
            paths=view.link_paths[0]
            for index,path in enumerate(paths):self.link_lookup[path]=(role,index)
            position,velocity=wrapper.get_solver_iteration_counts()
            prim=wrapper.prims[0]
            art_report[role]={'root':root,'view_count':view.count,'max_links':view.max_links,
                'link_paths':paths,'max_dofs':view.max_dofs,
                'schema_resolved_position_iterations':position.numpy().tolist(),
                'schema_resolved_velocity_iterations':velocity.numpy().tolist(),
                'position_iterations_authored':prim.GetAttribute('physxArticulation:solverPositionIterationCount').HasAuthoredValueOpinion(),
                'velocity_iterations_authored':prim.GetAttribute('physxArticulation:solverVelocityIterationCount').HasAuthoredValueOpinion()}
        if any(path not in self.link_lookup for path in self.roles.values()):
            raise RuntimeError('A selected measured body is absent from actual articulation links')
        scene=PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath('/World/Physics'))
        self.preflight={'scope':'DIAGNOSTIC_PUBLIC_API_CONFIGURATION_READBACK',
            'required_backend':'tensor; raise_on_unsupported=True; raise_on_fallback=True',
            'rigid_tensor_entity_valid':bodies.is_physics_tensor_entity_valid(),
            'physics_engine':manager.get_active_physics_engine(),'scene_solver_type':scene.GetSolverTypeAttr().Get(),
            'enable_external_forces_every_iteration':scene.GetEnableExternalForcesEveryIterationAttr().Get(),
            'enable_GPU_dynamics':scene.GetEnableGPUDynamicsAttr().Get(),
            'articulations':art_report,'selected_body_roles':self.roles,
            'prospective_solver_configuration':copy.deepcopy(spec.get('solver_configuration')),
            'configuration_readback_limit':'Articulation iteration API reports schema-resolved USD settings; native island iterations are not exposed here.'}
        if not self.preflight['rigid_tensor_entity_valid']:raise RuntimeError('Diagnostic tensor entity is invalid')
        expected=spec.get('solver_configuration',{}).get('articulation_iteration_override')
        if expected is not None:
            for state in art_report.values():
                if (state['schema_resolved_position_iterations']!=[[expected['position']]]
                        or state['schema_resolved_velocity_iterations']!=[[expected['velocity']]]
                        or not state['position_iterations_authored'] or not state['velocity_iterations_authored']):
                    raise RuntimeError('Actual articulation configuration differs from the prospective solver profile')
        expected_external=spec.get('solver_configuration',{}).get('external_forces_every_iteration_override')
        expected_solver=spec.get('solver_configuration',{}).get('scene_solver_override')
        if expected_solver is not None and (
                self.preflight['scene_solver_type']!=expected_solver
                or self.preflight['enable_external_forces_every_iteration'] is not False):
            raise RuntimeError('Actual isolated PGS configuration differs from the prospective solver profile')
        if expected_external is not None:
            if (self.preflight['enable_external_forces_every_iteration'] is not expected_external
                    or self.preflight['scene_solver_type']!='TGS'):
                raise RuntimeError('Actual TGS external-force configuration differs from the prospective solver profile')
        if expected_external is not None or expected_solver is not None:
            for state in art_report.values():
                if (state['schema_resolved_position_iterations']!=[[32]]
                        or state['schema_resolved_velocity_iterations']!=[[1]]
                        or state['position_iterations_authored'] or state['velocity_iterations_authored']):
                    raise RuntimeError('Isolated scene-solver diagnostic must retain baseline articulation32/1 defaults')

    def read(self,tick,time_s,phase):
        with self.backend.use_backend('tensor',raise_on_unsupported=True,raise_on_fallback=True):
            if not self.bodies.is_physics_tensor_entity_valid():raise RuntimeError('Diagnostic rigid tensor entity became invalid')
            p,q=[a.numpy().copy() for a in self.bodies.get_world_poses(indices=self.indices)]
            velocity=self.velocity_matrix(self.bodies.get_velocities(indices=self.indices)).copy()
            local=self.bodies.get_coms(indices=self.indices)[0].numpy().copy()
            com=self.world_com(p,q,local)
            transforms={r:v.get_link_transforms().numpy().copy()[0] for r,v in self.views.items()}
            link_velocity={r:v.get_link_velocities().numpy().copy()[0] for r,v in self.views.items()}
            arts={r:{'dof_positions':v.get_dof_positions().numpy().copy()[0].tolist(),
                     'dof_velocities':v.get_dof_velocities().numpy().copy()[0].tolist()} for r,v in self.views.items()}
            actual_backend=self.backend.get_current_backend(['tensor','usd','fabric'])
            data=[a.numpy().copy() for a in self.contacts.get_contact_force_data(dt=self.dt)]
            matrix=self.contacts.get_contact_force_matrix(dt=self.dt).numpy().copy()
        states={}
        for i,role in enumerate(self.roles_list):
            path=self.roles[role];art,index=self.link_lookup[path];pose=transforms[art][index]
            states[role]={'body':path,'position_m':p[i].tolist(),'quaternion_wxyz':q[i].tolist(),
                'COM_world_m':com[i].tolist(),'velocity_world_COM':velocity[i].tolist(),
                'articulation_position_m':pose[:3].tolist(),
                'articulation_quaternion_wxyz':pose[[6,3,4,5]].tolist(),
                'articulation_velocity_world_COM':link_velocity[art][index].tolist()}
        base=self.roles_list.index('base');patches={}
        for role,column in [('selected',0),('opposing',3)]:
            hand=self.roles_list.index(role)
            patches[role]=self.contact_patch(data,matrix,column,com[base],velocity[base],com[hand],velocity[hand],
                row=0,object_body=self.roles['base'],hand_body=self.roles[role])
        return {'t':time_s,'physics_step_index':tick,'phase':phase,'backend':actual_backend,
                'bodies':states,'articulations':arts,'contact_patches':patches}
