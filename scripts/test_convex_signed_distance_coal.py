"""Analytic controls for the collider distance representation, run in CS01 IK env."""
import itertools
import unittest
import numpy as np
import coal
from convex_signed_distance_coal import convex, distance


class ConvexDistanceControls(unittest.TestCase):
    def setUp(self):
        self.cube=np.array(list(itertools.product([-1.,1.],repeat=3)))
        self.extra=np.array(list(itertools.product(np.linspace(-.8,.8,5),repeat=3)))

    def test_unused_vertex_order_cannot_change_separation(self):
        sphere_pose=np.eye(4);sphere_pose[0,3]=2.
        variants=[self.cube,np.vstack([self.extra,self.cube]),
                  np.vstack([self.cube,self.extra]),np.vstack([self.cube,self.cube])]
        for vertices in variants:
            self.assertAlmostEqual(distance(coal.Sphere(.1),sphere_pose,
                                           convex(vertices),np.eye(4)),.9,places=5)

    def test_overlap_negative_control_and_pose_translation(self):
        cube_pose=np.eye(4);cube_pose[:3,3]=[10.,-3.,2.]
        sphere_pose=cube_pose.copy();sphere_pose[0,3]+=1.05
        gap=distance(coal.Sphere(.1),sphere_pose,
                     convex(np.vstack([self.extra,self.cube])),cube_pose)
        self.assertLess(gap,-.0499)
        self.assertGreater(gap,-.0501)

    def test_interior_sphere_cannot_be_reported_separated(self):
        self.assertLess(distance(coal.Sphere(.1),np.eye(4),
                                 convex(np.vstack([self.extra,self.cube])),np.eye(4)),0.)


if __name__=='__main__':
    unittest.main()
