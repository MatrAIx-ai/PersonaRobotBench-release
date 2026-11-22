"""Experimental authored palm-up flange orientation; no sign motion recipe.

Retains independently measured mount19 distal axis/flange clearance. Rotate
fixed connector180 degrees around wrist distal X to make neutral palms up.
This is an authored workspace/connector design alternative, not a claimed
manufacturer orientation. Requires new physical mount/endpoint validation;
released shape/collision vertices and all task tolerances stay unchanged.
"""
import math
from signing_mount_v19 import specification as baseline
VERSION='AUTHORED-PALMUP-FLANGE-MOUNT-28.0'
def specification(side):
 s=baseline(side);s.update(version=VERSION,rotation_hand_to_wrist_wxyz=[0.,math.sqrt(.5),0.,math.sqrt(.5)],axis_mapping='hand +Z distal maps to wrist +X distal; hand +X palmar maps to wrist +Z',scope='Authored alternative fixed mechanical connector orientation for workspace accessibility; no shape scaling/collider change or manufacturer certification; new physical calibration mandatory')
 return s
