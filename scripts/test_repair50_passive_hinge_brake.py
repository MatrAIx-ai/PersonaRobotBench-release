"""Passivity/unit regressions only; not physical controls or success evidence."""
import unittest
import numpy as np
from repair50_passive_hinge_brake import parameters

class BrakeTests(unittest.TestCase):
    def test_finite_drag_never_supplies_rotary_energy(self):
        p=parameters(.15,[.1,0,.02],1.)
        velocity=np.r_[-1e3,-10.,-.01,0.,.01,10.,1e3]
        torque=np.clip(-p['damping_Nm_s_per_rad']*velocity,-p['maximum_torque_Nm'],p['maximum_torque_Nm'])
        self.assertTrue(np.all(torque*velocity<=0));self.assertEqual(torque[3],0.)
        self.assertLessEqual(abs(torque).max(),1.)

    def test_axis_com_does_not_create_a_spurious_gravity_lever(self):
        a=parameters(.15,[.1,0,.02],1.);b=parameters(.15,[.1,0,10.],1.)
        self.assertEqual(a['maximum_torque_Nm'],b['maximum_torque_Nm'])
        self.assertAlmostEqual(a['maximum_torque_Nm'],1.2*.15*9.81*.1)

if __name__=='__main__':unittest.main()
