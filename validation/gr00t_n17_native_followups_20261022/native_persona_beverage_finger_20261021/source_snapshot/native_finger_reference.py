"""Derived finger-base midpoint, using native attachment geometry only."""
import copy
import numpy as np

def derive_reference(baseline):
    data=copy.deepcopy(baseline);provenance={}
    for side in ['left','right']:
        a=baseline['joints'][f'{side}_hand_index_0_joint'];b=baseline['joints'][f'{side}_hand_middle_0_joint']
        assert a['parent']==b['parent']==f'{side}_hand_palm_link'
        assert np.linalg.norm(a['local_pos1'])<1e-8 and np.linalg.norm(b['local_pos1'])<1e-8
        midpoint=((np.asarray(a['local_pos0'])+np.asarray(b['local_pos0']))/2).tolist()
        data['joints'][f'{side}_finger_base_reference_fixed']={'parent':f'{side}_hand_palm_link','child':f'{side}_finger_base_reference','type':'fixed','local_pos0':midpoint,'local_pos1':[0,0,0],'local_rot0':[1,0,0,0],'local_rot1':[1,0,0,0]}
        provenance[side]={'definition':'Midpoint of original index_0/middle_0 attachment anchors, orientation of native palm','palm_local_position_m':midpoint,'source_joints':[f'{side}_hand_index_0_joint',f'{side}_hand_middle_0_joint']}
    data['derived_reference_provenance']={'scope':'Internal adapter graph only, no USD physics/robot/object edits, no source-motion or scoring changes. Training-reference equivalence unverified.','references':provenance}
    return data
