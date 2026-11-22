"""Analytical geometry checks for the independent clearance audit."""
import unittest
import numpy as np
from beverage_selection._support.clearance import convex_distance, Collider


def box(center,half):
    return lambda d:np.asarray(center)+np.sign(d)*np.asarray(half)


def ball(center,radius):
    return lambda d:np.asarray(center)+radius*d/max(np.linalg.norm(d),1e-15)


class ClearanceTests(unittest.TestCase):
    def test_separated_boxes(self):
        lo,hi=convex_distance(box([0,0,0],[1,1,1]),box([3,4,0],[1,1,1]))
        self.assertLessEqual(lo,np.sqrt(5)+1e-8)
        self.assertGreaterEqual(hi,np.sqrt(5)-1e-8)
        self.assertLess(hi-lo,1e-6)

    def test_nonuniform_sphere_is_conservative(self):
        c=Collider.__new__(Collider);c.kind='Sphere';c.radius=1.;c.pose=np.diag([2.,1.,1.,1.])
        self.assertAlmostEqual(c.support(np.array([0.,1.,0.]))[1],2.)

    def test_overlap(self):
        lo,hi=convex_distance(box([0,0,0],[1,1,1]),box([.5,.5,.5],[1,1,1]))
        self.assertEqual(lo,0.)
        self.assertLess(hi,1e-7)

    def test_spheres_and_translation(self):
        for offset in [np.zeros(3),np.array([100.,-20.,7.])]:
            lo,hi=convex_distance(ball(offset,1.),ball(offset+[0,0,3.],.5))
            self.assertAlmostEqual(lo,1.5,places=6)
            self.assertAlmostEqual(hi,1.5,places=6)


if __name__=='__main__':unittest.main()
