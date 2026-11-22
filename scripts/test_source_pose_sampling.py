"""Contract tests for the explicitly authorized source substep adapter."""
import unittest
import numpy as np
from source_pose_sampling import between_positions,between_quaternions

class SourceSampling(unittest.TestCase):
 def test_native_anchors_exact_and_inputs_immutable(self):
  p0=np.array([[1.,2,3]]);p1=np.array([[4.,5,6]]);q0=np.array([[1.,0,0,0]]);q1=np.array([[-.5,.5,.5,.5]]);saved=[x.copy() for x in [p0,p1,q0,q1]]
  for u,expected_p,expected_q in [(0,p0,q0),(1,p1,q1)]:
   np.testing.assert_array_equal(between_positions(p0,p1,u),expected_p);np.testing.assert_array_equal(between_quaternions(q0,q1,u),expected_q)
  between_positions(p0,p1,.3);between_quaternions(q0,q1,.3)
  for x,old in zip([p0,p1,q0,q1],saved):np.testing.assert_array_equal(x,old)
 def test_midpoint_and_shortest_rotation(self):
  np.testing.assert_allclose(between_positions(np.array([0.,0,0]),np.array([2.,4,6]),.5),[1,2,3])
  q=between_quaternions([1,0,0,0],[-2**-.5,0,0,-2**-.5],.5)
  np.testing.assert_allclose(q,[np.cos(np.pi/8),0,0,np.sin(np.pi/8)],atol=1e-14)
 def test_sign_equivalent_rotations_and_no_extrapolation(self):
  np.testing.assert_allclose(between_quaternions([1,0,0,0],[-1,0,0,0],.5),[1,0,0,0])
  for u in [-.01,1.01]:
   with self.assertRaises(ValueError):between_positions(np.zeros(3),np.ones(3),u)
   with self.assertRaises(ValueError):between_quaternions([1,0,0,0],[1,0,0,0],u)

if __name__=='__main__':unittest.main()
