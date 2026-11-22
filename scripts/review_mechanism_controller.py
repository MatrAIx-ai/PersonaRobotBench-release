"""Return to the shared neutral pose after releasing the presentation cover."""
from scripts.clear_mechanism_controller import ClearMechanismController

class ReviewMechanismController(ClearMechanismController):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.review_return_added=False

    def step(self,observation,dt):
        result=super().step(observation,dt)
        if self.cover_released and not self.review_return_added:
            self.review_return_added=True
            park={n:v for n,v in self.home.items() if any(token in n for token in ('shoulder','elbow','wrist','waist'))}
            self.queue.extend([{'phase':'return_to_review_pose','duration':3.,'joints':park},
                               {'phase':'review_pose_settle','duration':1.}])
        return result
