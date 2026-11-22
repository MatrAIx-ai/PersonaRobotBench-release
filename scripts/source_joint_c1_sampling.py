"""Opt-in C1 substep references through immutable native keyframes.

This is an interpolant, not recovered measured velocity or an edited motion
archive. Native execution link arrays are returned verbatim at their timestamps.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation,RotationSpline
from interaction_geometry import forward_kinematics


class NativeJointC1:
    def __init__(self,source,graph,initial,finger_references,wrist_references,
                 paths,native_positions,native_quaternions):
        self.times=source['target_times_seconds'].copy()
        self.graph=graph;self.initial=dict(initial);self.paths=list(paths)
        self.native_positions=native_positions.copy();self.native_quaternions=native_quaternions.copy()
        self.names=list(source['joint_names']);self.values=source['joint_positions_rad'].copy()
        if wrist_references:
            for i,reference in enumerate(wrist_references):
                for name,value in reference.items():self.values[i,self.names.index(name)]=value
        self.angles=PchipInterpolator(self.times,self.values,axis=0,extrapolate=False)
        self.finger_names=list(finger_references[0]) if finger_references else []
        self.fingers=PchipInterpolator(self.times,[[r[n] for n in self.finger_names] for r in finger_references],axis=0,extrapolate=False) if finger_references else None
        ri=list(source['g1_link_names']).index('pelvis')
        self.root_positions=source['g1_positions_m'][:,ri].copy()
        self.root_quaternions=source['g1_quaternions_wxyz'][:,ri].copy()
        self.root_position_curve=PchipInterpolator(self.times,self.root_positions,axis=0,extrapolate=False)
        self.root_rotation_curve=RotationSpline(self.times,Rotation.from_quat(self.root_quaternions[:,[1,2,3,0]]))
        # Confirm the canonical model represents the same archived body. The
        # exact archive/native arrays still take precedence at every native time.
        maximum=0.
        for i in range(len(self.times)):
            m=np.eye(4);m[:3,3]=self.root_positions[i];m[:3,:3]=Rotation.from_quat(self.root_quaternions[i][[1,2,3,0]]).as_matrix()
            fk=forward_kinematics(m,graph,dict(zip(self.names,source['joint_positions_rad'][i])))
            for j,name in enumerate(source['g1_link_names']):maximum=max(maximum,float(abs(fk['/World/Robot/'+str(name)][:3,3]-source['g1_positions_m'][i,j]).max()))
        assert maximum<2e-6,'Canonical body FK differs from archive; do not silently change source representation'
        self.maximum_native_model_position_difference_m=maximum
        dp=[];dr=[]
        for i in range(len(self.times)):
            m=np.eye(4);m[:3,3]=self.root_positions[i];m[:3,:3]=Rotation.from_quat(self.root_quaternions[i][[1,2,3,0]]).as_matrix()
            fingers=finger_references[i] if finger_references else {}
            fk=forward_kinematics(m,graph,{**self.initial,**dict(zip(self.names,self.values[i])),**fingers})
            rotations=np.array([fk[path][:3,:3] for path in self.paths])
            actual=Rotation.from_quat(self.native_quaternions[i][:,[1,2,3,0]]).as_matrix()
            dp.append(self.native_positions[i]-np.array([fk[path][:3,3] for path in self.paths]))
            dr.append(Rotation.from_matrix(actual@rotations.transpose(0,2,1)).as_rotvec())
        dp=np.array(dp);dr=np.array(dr)
        self.maximum_pose_calibration_m=float(np.linalg.norm(dp,axis=-1).max())
        self.maximum_rotation_calibration_rad=float(np.linalg.norm(dr,axis=-1).max())
        assert self.maximum_pose_calibration_m<5e-6 and self.maximum_rotation_calibration_rad<1e-5,'Native/model mismatch exceeds numerical coordinate calibration'
        # Smooth micro-scale export/frame corrections keep link references C1
        # while honoring the archive exactly, rather than snapping at nodes.
        self.position_calibration=PchipInterpolator(self.times,dp,axis=0,extrapolate=False)
        self.rotation_calibration=PchipInterpolator(self.times,dr,axis=0,extrapolate=False)

    def native_index(self,t):
        k=int(np.argmin(abs(self.times-t)))
        return k if abs(float(self.times[k])-t)<1e-10 else None

    def joint_values(self,t):
        k=self.native_index(t)
        return self.values[k].copy() if k is not None else np.asarray(self.angles(t))

    def finger_values(self,t):
        return dict(zip(self.finger_names,map(float,self.fingers(t)))) if self.fingers is not None else {}

    def sample(self,t):
        k=self.native_index(t)
        if k is not None:return self.native_positions[k].copy(),self.native_quaternions[k].copy()
        m=np.eye(4);m[:3,3]=self.root_position_curve(t);m[:3,:3]=self.root_rotation_curve(t).as_matrix()
        q={**self.initial,**dict(zip(self.names,self.joint_values(t))),**self.finger_values(t)}
        fk=forward_kinematics(m,self.graph,q)
        positions=np.array([fk[path][:3,3] for path in self.paths])+self.position_calibration(t)
        rotations=Rotation.from_rotvec(self.rotation_calibration(t)).as_matrix()@np.array([fk[path][:3,:3] for path in self.paths])
        quaternions=Rotation.from_matrix(rotations).as_quat()[:,[3,0,1,2]]
        return positions,quaternions
