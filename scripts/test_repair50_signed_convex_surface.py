"""Geometry optimizer regressions, not physical controls or task success."""
import unittest
import numpy as np
from scipy.optimize import least_squares
from fit_repair50_bimanual_ball_cs01 import ConvexSurface

class SignedSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.shape=ConvexSurface(np.array([[x,y,z] for x in [-.02,.02] for y in [-.03,.03] for z in [-.04,.04]]))

    def test_inside_signed_distance_and_gradient(self):
        p=np.array([.007,0,0]);d,g=self.shape.query_signed(p)
        self.assertAlmostEqual(d,-.013)
        np.testing.assert_allclose(g,[1,0,0],atol=1e-12)
        numerical=np.array([(self.shape.query_signed(p+np.eye(3)[i]*1e-7)[0]-self.shape.query_signed(p-np.eye(3)[i]*1e-7)[0])/2e-7 for i in range(3)])
        np.testing.assert_allclose(g,numerical,atol=1e-8)
        self.assertEqual(self.shape.query(p)[0],0.)

    def test_sphere_seed_can_escape_inside_collider(self):
        fit=least_squares(lambda x:[min(0,self.shape.query_signed(np.array([x[0],0,0]))[0]-.01)], [.007],gtol=1e-12)
        self.assertGreaterEqual(fit.x[0],.03-1e-8)
        self.assertGreaterEqual(self.shape.query_signed(np.array([fit.x[0],0,0]))[0]-.01,-1e-8)

    def test_outside_distance_contract_preserved(self):
        for p in [np.array([.05,0,0]),np.array([.04,.05,.01])]:
            a,b=self.shape.query_signed(p);c,d=self.shape.query(p)
            self.assertAlmostEqual(a,c);np.testing.assert_allclose(b,d)

if __name__=='__main__':unittest.main()
