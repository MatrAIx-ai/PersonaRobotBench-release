"""Regression against thin-wall misses; independent linear-program oracle."""
import itertools,unittest
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.optimize import linprog
from source_pour_geometry import box_hull_gap

def vertices(center,rotation,half):
    return np.array(list(itertools.product([-1,1],repeat=3)))*half@rotation.T+center

class ClearanceTests(unittest.TestCase):
    def test_axis_aligned_and_input_immutability(self):
        points=vertices(np.zeros(3),np.eye(3),np.full(3,.5));h=ConvexHull(points);axes=h.equations[:,:3]
        c=np.array([[2.,0,0],[.9,0,0]]);r=np.array([np.eye(3)]*2);half=np.full((2,3),.5);saved=[x.copy() for x in [points,c,r,half]]
        gap,n=box_hull_gap(points,axes,(points@axes.T).min(0),-h.equations[:,3],c,r,half)
        np.testing.assert_allclose(gap,[1.,-.1]);np.testing.assert_allclose(np.linalg.norm(n,axis=1),1.)
        for x,before in zip([points,c,r,half],saved):np.testing.assert_array_equal(x,before)

    def test_thin_wall_between_sparse_sample_heights(self):
        # 8 mm finger patch lies between 20 mm-spaced wall surface samples.
        points=vertices(np.array([0.,0.,.010]),np.eye(3),np.array([.005,.005,.004]));h=ConvexHull(points);axes=h.equations[:,:3]
        gap,_=box_hull_gap(points,axes,(points@axes.T).min(0),-h.equations[:,3],np.zeros((1,3)),np.eye(3)[None],np.array([[.0015,.03,.08]]))
        self.assertLess(gap[0],0)

    def test_random_rotations_against_exact_convex_intersection(self):
        rng=np.random.default_rng(43);intersections=0
        for _ in range(80):
            points=vertices(rng.uniform(-.2,.2,3),Rotation.random(random_state=rng).as_matrix(),rng.uniform(.05,.2,3));h=ConvexHull(points);axes=h.equations[:,:3]
            c=rng.uniform(-.2,.2,3);r=Rotation.random(random_state=rng).as_matrix();half=rng.uniform(.05,.2,3)
            box_axes=np.r_[r.T,-r.T];box_d=np.r_[-half-r.T@c,-half+r.T@c]
            eq=np.r_[h.equations,np.c_[box_axes,box_d]]
            oracle=linprog([0,0,0,-1],A_ub=np.c_[eq[:,:3],np.ones(len(eq))],b_ub=-eq[:,3],bounds=[(None,None)]*3+[(0,None)],method='highs')
            gap,_=box_hull_gap(points,axes,(points@axes.T).min(0),-h.equations[:,3],c[None],r[None],half[None])
            if oracle.success and oracle.x[-1]>1e-7:
                intersections+=1;self.assertLessEqual(gap[0],1e-8,'Missed a true intersection')
        self.assertGreater(intersections,10)

if __name__=='__main__':unittest.main()
