"""Side approach for hinged panels using the same joint-only trajectory engine."""
import numpy as np
from scripts.interaction_plan_controller import InteractionPlanController
from scripts.visual_press_controller import press_rotation

class MechanismPlanController(InteractionPlanController):
    def _move(self,label,point,rotation,side,duration):
        point=np.array(point,dtype=float)
        rotation=press_rotation(self.k.root_pose[:3,0])
        if '_lid_' in label or '_cover_' in label:
            # Contact the panel from the nearby side, following its measured
            # hinge arc with the native fingertip. A perpendicular palm at
            # the far rim is beyond this fixed-base arm's wrist range.
            if '_cover_' in label and not label.endswith(('_clearance','_clear')):point[0]-=.18
        super()._move(label,point,rotation,side,duration)
