import unittest
from pxr import Usd,UsdGeom,UsdPhysics,Gf
from audit_initial_prop_overlaps import audit,enclosing_unit_sphere
from scipy.spatial import ConvexHull
import numpy as np

class InitialSolidTests(unittest.TestCase):
    def fixture(self,x):
        s=Usd.Stage.CreateInMemory();UsdGeom.Xform.Define(s,'/World/SourceSceneCandidate/Objects/box');UsdPhysics.RigidBodyAPI.Apply(s.GetPrimAtPath('/World/SourceSceneCandidate/Objects/box'))
        cube=UsdGeom.Cube.Define(s,'/World/SourceSceneCandidate/Objects/box/Shape');cube.CreateSizeAttr(1);cube.AddTranslateOp().Set(Gf.Vec3d(0,0,.032));cube.AddScaleOp().Set(Gf.Vec3f(.07,.05,.06));UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdGeom.Xform.Define(s,'/World/SourceSceneCandidate/Objects/crumb');UsdPhysics.RigidBodyAPI.Apply(s.GetPrimAtPath('/World/SourceSceneCandidate/Objects/crumb'));c=UsdGeom.Cylinder.Define(s,'/World/SourceSceneCandidate/Objects/crumb/Shape');c.CreateRadiusAttr(.007);c.CreateHeightAttr(.01);c.CreateAxisAttr('Z');c.AddTranslateOp().Set(Gf.Vec3d(x,0,.007));UsdPhysics.CollisionAPI.Apply(c.GetPrim());return s
    def test_crumb_overlapping_box_is_rejected(self):self.assertEqual(audit(self.fixture(.03))['status'],'FAIL')
    def test_three_mm_separation_is_accepted(self):self.assertEqual(audit(self.fixture(.045))['status'],'PASS')
    def test_overlapping_parts_of_one_compound_are_legal(self):
        s=self.fixture(.045);cube=UsdGeom.Cube.Define(s,'/World/SourceSceneCandidate/Objects/box/Connector');cube.CreateSizeAttr(.01);cube.AddTranslateOp().Set(Gf.Vec3d(0,0,.032));UsdPhysics.CollisionAPI.Apply(cube.GetPrim());self.assertEqual(audit(s)['status'],'PASS')
    def test_sphere_approximation_encloses_true_surface(self):
        equations=ConvexHull(enclosing_unit_sphere()).equations
        # Every face must be at least unit distance from the sphere center.
        self.assertTrue(np.all(-equations[:,3]/np.linalg.norm(equations[:,:3],axis=1)>=1-1e-10))
    def test_sphere_in_box_is_not_silently_ignored(self):
        s=self.fixture(.045);sphere=UsdGeom.Sphere.Define(s,'/World/SourceSceneCandidate/Objects/crumb/Sphere');sphere.CreateRadiusAttr(.005);sphere.AddTranslateOp().Set(Gf.Vec3d(0,0,.032));UsdPhysics.CollisionAPI.Apply(sphere.GetPrim());self.assertEqual(audit(s)['status'],'FAIL')

if __name__=='__main__':unittest.main()
