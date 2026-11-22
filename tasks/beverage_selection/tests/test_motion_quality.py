"""Ensure recorded command jumps and idle-wrist twists cannot pass review."""
import unittest
from beverage_selection.motion_quality import assess


class MotionQualityTests(unittest.TestCase):
    def example(self):
        q={'left_shoulder_pitch_joint':.2,'right_wrist_roll_joint':0.,'waist_yaw_joint':0.}
        return ([{'joints':q.copy()} for _ in range(5)],
                [{'joint_targets_rad':q.copy()} for _ in range(4)])

    def test_stationary_neutral_pose(self):
        trace,commands=self.example()
        self.assertTrue(assess(trace,commands)['passed'])

    def test_jump_and_twist_rejected(self):
        trace,commands=self.example()
        commands[2]['joint_targets_rad']['right_wrist_roll_joint']=1.
        result=assess(trace,commands)
        self.assertFalse(result['checks']['arm_and_waist_target_speed_at_most_0_7_rad_s'])
        self.assertFalse(result['checks']['neutral_idle_wrist_targets'])


if __name__=='__main__':unittest.main()
