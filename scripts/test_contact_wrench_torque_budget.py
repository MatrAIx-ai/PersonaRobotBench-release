import unittest
from contact_wrench_torque_budget import minimum_contact_torque_factor as solve

class TorqueBudgetTests(unittest.TestCase):
    def test_single_normal_force_has_exact_lever_arm_moment(self):
        contacts=[dict(point=[1,0,0],normal=[0,1,0],ancestors=['joint'])]
        joints={'joint':dict(position=[0,0,0],axis=[0,0,1],cap_Nm=2)}
        result=solve(contacts,joints,[0,3,0],[0,0,0],[1,0,0])
        self.assertAlmostEqual(result['minimum_normalized_contact_moment'],1.5,places=6)
        self.assertLess(result['equality_residual'],1e-7)
    def test_wrong_force_direction_is_infeasible(self):
        result=solve([dict(point=[0,0,0],normal=[0,0,1],ancestors=['j'])],{'j':dict(position=[0,0,0],axis=[1,0,0],cap_Nm=1)},[0,0,-1],[0,0,0],[0,0,0])
        self.assertTrue(result['status'].startswith('INFEASIBLE'))
    def test_palm_support_does_not_consume_finger_moment(self):
        result=solve([dict(point=[0,0,0],normal=[0,0,1],ancestors=[])],{'j':dict(position=[1,0,0],axis=[0,1,0],cap_Nm=1)},[0,0,10],[0,0,0],[0,0,0])
        self.assertAlmostEqual(result['minimum_normalized_contact_moment'],0,places=7)

if __name__=='__main__':unittest.main()
