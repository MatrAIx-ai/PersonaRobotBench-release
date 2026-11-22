"""Explicit exact386 placement-path repair; original controls/scorer stay unchanged.

Only the low-level path of an already requested place_hand may acquire one
outward waypoint. This does not select a subsequent semantic action. The dense
CPU clearance screen is prospective planning, not native physical evidence.
"""
import copy
import hashlib
import json
import math

import numpy as np

CONTRACT_VALUE_SHA256='ba3fd13a932006ba3f469f29d6d0f57e9b4c550be4fb26f472efef9196782c14'
PLANNING_MARGIN_M=.003
MINIMUM_PATH_SAMPLES=161
MAXIMUM_JOINT_SAMPLE_RAD=.015
OUTWARD_OFFSETS_M=(.02,.04,.06,.08,.10)
FORWARD_OFFSETS_M=(0.,.03,.06)
STATE_FIELDS=('placement','left_placement','contact','hand_touch')


def validate_contract(contract):
    digest=hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    if digest!=CONTRACT_VALUE_SHA256:
        raise ValueError('Placement adapter requires the unchanged exact BED386 contract')


def path_minimum(native,env,start,goal):
    from components_sign_humanoid_kinematics import forward
    from components_sign_humanoid_metrics import hull_arrays,hull_distance
    start=np.asarray(start,float);goal=np.asarray(goal,float)
    if start.shape!=(len(env.names),)or goal.shape!=start.shape or not np.isfinite([start,goal]).all():
        raise ValueError('Finite complete native joint path required')
    count=max(MINIMUM_PATH_SAMPLES,1+math.ceil(float(np.max(np.abs(goal-start)))/MAXIMUM_JOINT_SAMPLE_RAD))
    if count>4096:raise ValueError('Native placement path exceeds bounded CPU sampling')
    root=env.spec.get('hand_root','/World/Hand/')
    paths=[p for p in env.spec['links'].values()if p.startswith(root)]
    if not paths:raise ValueError('Native right-hand body inventory is empty')
    hulls=hull_arrays(env.spec);minimum=math.inf
    for w in np.linspace(0.,1.,count):
        poses=forward(env.model.model,dict(zip(env.names,start*(1-w)+goal*w)))
        inverse=np.linalg.inv(poses[env.spec['links']['torso_link']])
        points=np.array([(inverse@poses[p])[:3,3]for p in paths])
        values=hull_distance(points,hulls)
        if not np.isfinite(values).all():raise ValueError('Nonfinite native path clearance')
        minimum=min(minimum,float(values.min()))
    return minimum,count


def environment_class(native):
    class BedPlacementEnvironment(native.SignHumanoidEnvironment):
        def __init__(self,*args,**kwargs):
            contract=args[6]if len(args)>6 else kwargs['contract']
            validate_contract(contract)
            super().__init__(*args,**kwargs)
            if self.two or self.mirror:raise ValueError('Exact386 single-hand controller required')

        def _execute_one(self,action):
            if action['skill']!='place_hand':return super()._execute_one(action)
            if self._plan is not None:raise ValueError('Nested placement planning is unsupported')
            saved={key:copy.deepcopy(getattr(self,key))for key in STATE_FIELDS}
            self._plan=[]
            try:
                result=super()._execute_one(action)
                moves=self._plan
                planned={key:copy.deepcopy(getattr(self,key))for key in STATE_FIELDS}
            finally:
                self._plan=None
                for key,value in saved.items():setattr(self,key,value)
            if result['status']!='success':return result
            if len(moves)!=1:raise ValueError('Original placement must plan exactly one native move')
            goal,duration,joints=moves[0]
            start=self.command.copy();measured=np.asarray(self.read_joints(),float)
            threshold=-float(self.contract['criteria']['penetration_max_m'])+PLANNING_MARGIN_M
            direct,n=path_minimum(native,self,start,goal)
            measured_direct,m=path_minimum(native,self,measured,goal)
            segments=[(goal,duration)];proof=dict(adapter='bed386_dense_placement_v1',original_final_target=goal.tolist(),
                original_duration_s=duration,direct_minimum_m=min(direct,measured_direct),planning_minimum_m=threshold,
                samples=n+m,waypoint_body_offset_m=None)
            if min(direct,measured_direct)<threshold:
                placement=planned['placement']
                if placement is None:return dict(status='failed',reason='Unsafe rest placement path; no motion executed',placement_path=proof)
                origin,axes,hand_axes=self._hand_axes(placement)
                found=None
                for dx in FORWARD_OFFSETS_M:
                    for outward in OUTWARD_OFFSETS_M:
                        offset=np.array([dx,-outward,0.]);center=origin+axes@(np.asarray(placement['center_body_m'])+offset)
                        solution,error=self.model.solve(dict(zip(self.names,measured)),center=center,axes=hand_axes,joints=self.model.arm)
                        if not np.isfinite([error['position_m'],error['rotation_rad']]).all():raise ValueError('Nonfinite native IK error')
                        if error['position_m']>native.IK_TOLERANCE['position_m']or error['rotation_rad']>native.IK_TOLERANCE['rotation_rad']:continue
                        via=start.copy()
                        for name in self.model.arm:via[self.index[name]]=solution[name]
                        checks=[path_minimum(native,self,a,b)for a,b in ((start,via),(measured,via),(via,goal))]
                        if min(value for value,_ in checks)<threshold:continue
                        first=max(duration/2,float(np.max(np.abs(via-start)))/native.ARM_SPEED_RAD_S)
                        second=max(duration/2,float(np.max(np.abs(goal-via)))/native.ARM_SPEED_RAD_S)
                        found=[(via,first),(goal,second)]
                        proof.update(waypoint_body_offset_m=offset.tolist(),planned_segment_minima_m=[value for value,_ in checks],
                            samples=proof['samples']+sum(count for _,count in checks),planned_duration_s=first+second)
                        break
                    if found is not None:break
                if found is None:return dict(status='failed',reason='No clear bounded native placement path; no motion executed',placement_path=proof)
                segments=found
            for key,value in planned.items():setattr(self,key,value)
            moved=None
            for target,seconds in segments:
                moved=self._move(target,seconds,'place_hand',joints)
                if moved['status']!='success':
                    self.placement=self.contact=self.hand_touch=None
                    break
            obs=self.observe()
            return {**result,**moved,'finished':False,'hand':obs['hand'],'thumb':obs['thumb'],'wrist':obs['wrist'],
                'placement_path':proof}
    return BedPlacementEnvironment
