"""Small backend-independent adapter for physical kinematic targets."""
import math


def set_target(view,position,orientation_wxyz,array):
    """Send one global XYZ+XYZW target to a participant-only tensor body view.

    ``array`` is the tensor frontend's array constructor (NumPy for the CPU
    runner). Using the target API preserves kinematic velocity and contacts;
    set_transforms/set_world_poses are reserved for episode reset.
    """
    if view.count!=1: raise ValueError("Participant view must contain exactly one body")
    if len(position)!=3 or len(orientation_wxyz)!=4: raise ValueError("Invalid participant pose")
    if not all(math.isfinite(float(v)) for v in [*position,*orientation_wxyz]): raise ValueError("Invalid participant pose")
    w,x,y,z=orientation_wxyz
    view.set_kinematic_targets(array([[*position,x,y,z,w]],dtype="float32"),array([0],dtype="uint32"))
