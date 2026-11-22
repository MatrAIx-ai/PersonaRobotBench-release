"""Execute the model's selected tiles using native fingertip mechanics."""
import copy
from backup_tasks.guided_tile_assistance._support.push_controller import PushController
from backup_tasks.guided_tile_assistance._support.motion import read_joint_positions
from backup_tasks.guided_tile_assistance._support.kinematics import USDJointKinematics

class TilePlanController(PushController):
    def __init__(self,stage,robot,device_config,action):
        plan=action['plan'];by_name={c['name']:c for c in device_config['controls']}
        for p in plan:
            if p['operation']!='push' or p['target'] not in by_name or abs(p['value']-.08)>1e-6:
                raise ValueError('This tile device supports an 80 mm forward push per chosen tile')
        self.robot=robot;self.kinematics=USDJointKinematics(stage)
        self.config={'scene_name':'guided_tile_assistance','controls':[copy.deepcopy(by_name[p['target']]) for p in plan]}
        self.persona=None;self.task='guided_tile_assistance';self.controls=self.config['controls']
        self.targets=read_joint_positions(robot);self.phase='initialize';self.control_index=0
        self.elapsed=0.;self.band_time=0.;self.ik_reports=[];self.phase_history=[]
        self._motion=None;self.last_observation=None;self.done=False
        self.metadata={'skill':'model_selected_native_tile_pushes','model_plan':copy.deepcopy(plan),
            'geometry_source':'Authored fixture dimensions and initial locations; measured fixture travel feedback',
            'persona_supplied_to_motor':False,'actuation':'Native robot joint drives only',
            'ik_reports':self.ik_reports,'phase_history':self.phase_history}
        self._start_control()
