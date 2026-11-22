"""Adapt the native task-68 skill without supplying personas or evaluator goals.

Initial source and goal geometry are RGB-D measurements. During execution,
object pose/yaw is simulator ground truth; this is explicitly a privileged
motor-feedback demo, not a sensor-only VLA. No object state is written.
"""
from types import SimpleNamespace
import numpy as np
from scripts.visual_press_controller import estimate_surface
from scripts.transfer_control import TransferPolicy

def ground_transfer(action,depth,calibration):
    surfaces={}
    for key in ('source_pixel','target_pixel'):
        p=action[key]
        surfaces[key]=estimate_surface(depth,p['x'],p['y'],calibration['intrinsics'],np.asarray(calibration['camera_world_opencv']),patch_radius=3)
        if surfaces[key]['inward_normal_world'][2]>-.90:raise ValueError(key+' must select a horizontal top face')
    source=np.array(surfaces['source_pixel']['point_world_m']);source[2]-=.05
    target=np.array(surfaces['target_pixel']['point_world_m']);target[2]+=.05
    if np.linalg.norm((target-source)[:2])>.85 or abs(source[2]-target[2])>.015:raise ValueError('Selections do not match calibrated same-table cube transfer')
    return {'source_center_m':source.tolist(),'destination_center_m':target.tolist(),'surfaces':surfaces,'shape_prior':'10 cm cube; no reference pose lookup'}

class VisualTransferController:
    def __init__(self,robot,action,geometry):
        facade=SimpleNamespace(robot=robot,persona=None,config={'task_type':'lifted_transfer','objects':{'container':{'initial_position':geometry['source_center_m'],'target_position':geometry['destination_center_m']}}})
        self.motor=TransferPolicy(facade,strategy=action['method'],grasp_region='body')
        self.metadata={'method':action['method'],'geometry':geometry,'feedback':'Measured simulator object position and quaternion; not given to Astra','native_controller':'scripts.transfer_control.TransferPolicy','persona_or_scoring_input':False,'actuation':'Robot joint position targets only','phase_history':self.motor.phase_history,'ik_reports':self.motor.ik_reports}
    def step(self,dt,state,time_s):
        return self.motor.step({'objects':{'container':state},'time_s':time_s},dt)
