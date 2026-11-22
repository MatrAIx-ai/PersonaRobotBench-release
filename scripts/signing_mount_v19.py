"""Authored flange-aligned G1/Sharpa fixed mount, independent of all sign tasks.

Released G1 wrist shell extends along local +X; measured elbow-to-wrist axis
has >0.998 dot with wrist +X in independent neutral calibration. Sharpa palm
base is Z=0 and its fingers extend +Z. Rotate hand +Z onto wrist +X, and place
its base just beyond the measured wrist flange. One millimetre is an explicit
authored fixed-connector clearance, NOT an allowed collision penetration.
No claim of a manufacturer-certified attachment or original-source hardware.
"""
import math
VERSION='AUTHORED-FLANGE-ALIGNED-MOUNT-19.0'
WRIST_FLANGE_X_MAX_M=.041500199586153065
CONNECTOR_CLEARANCE_M=.001
HAND_BASE_Z_MIN_M={'left':-1.04083261e-17,'right':-2.43937651e-16}
ROTATION_WXYZ=[math.sqrt(.5),0.,math.sqrt(.5),0.]

def specification(side):
 if side not in HAND_BASE_Z_MIN_M:raise ValueError('unknown hand side')
 return dict(version=VERSION,translation_in_wrist_m=[WRIST_FLANGE_X_MAX_M-HAND_BASE_Z_MIN_M[side]+CONNECTOR_CLEARANCE_M,0.,0.],rotation_hand_to_wrist_wxyz=ROTATION_WXYZ,axis_mapping='hand +Z distal maps to wrist +X distal; hand +X palmar maps to wrist -Z',source='Released wrist_yaw collision maxX and Sharpa palm collision minZ; independent elbow/wrist and palm-axis measurement',connector_clearance_m=CONNECTOR_CLEARANCE_M,scope='Authored fixed mechanical connector; no pose writes after reset, no query/sign targets, no hardware certification')
