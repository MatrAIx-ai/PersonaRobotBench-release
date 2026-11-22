"""Portable fixture integrity checks; no GPU and no motion modification."""
import hashlib,json,unittest
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,UsdUtils
from pour_water_scoring import vessel_masks
ROOT=Path(__file__).resolve().parents[1]

class SourcePourFixture(unittest.TestCase):
 def test_objects_inventory_and_provenance(self):
  geometries=[]
  for number in [120,159]:
   folder=ROOT/f'motion_player/task_models/groups/pour_water/source_locked/{number}';case=json.loads((folder/'fixture.json').read_text());path=folder/'fixture.usda';self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),case['fixture_sha256']);stage=Usd.Stage.Open(str(path));self.assertFalse(stage.GetPrimAtPath('/World/Actors'));self.assertFalse(case['holding_constraints']);self.assertFalse(case['runtime_object_commands']);self.assertFalse(case['shared_scene_persona_comparison_eligible']);self.assertEqual(UsdGeom.GetStageUpAxis(stage),'Z');self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage),1)
   refs=[];UsdUtils.ModifyAssetPaths(stage.GetRootLayer(),lambda ref:refs.append(ref) or ref);self.assertEqual(refs,[]);self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse()));self.assertEqual(len(case['source_timestamps_s']),176);self.assertTrue(np.all(np.diff(case['source_timestamps_s'])>0));self.assertEqual(case['physics_dt_recommended_s'],1/480)
   particles=UsdGeom.Points(stage.GetPrimAtPath('/World/MaterialParticles'));points=np.asarray(particles.GetPointsAttr().Get());model=case['water_measurement'];self.assertEqual(len(points),4200);self.assertEqual(model['particle_count'],4200);self.assertAlmostEqual(model['particle_volume_ml']*len(points),210);self.assertAlmostEqual(UsdPhysics.MassAPI(particles.GetPrim()).GetMassAttr().Get(),.21,places=6);np.testing.assert_array_equal(np.asarray(particles.GetVelocitiesAttr().Get()),np.zeros_like(points));self.assertTrue(particles.GetPrim().GetAttribute('physxParticle:fluid').Get());self.assertTrue(vessel_masks(points,np.array(case['initial_pitcher_position']),np.array(case['initial_pitcher_quaternion_wxyz']),model['vessels']['pitcher']).all())
   cache=UsdGeom.XformCache(Usd.TimeCode(0))
   for solid in Usd.PrimRange(stage.GetPrimAtPath('/World/SourceSceneCandidate/Objects/pitcher')):
    if not solid.IsA(UsdGeom.Cube):continue
    inverse=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(solid)).T);local=points@inverse[:3,:3].T+inverse[:3,3];self.assertFalse((abs(local)<.5-1e-7).all(1).any(),str(solid.GetPath()))
   bodies={}
   for name in ['pitcher','receiving_cup']:
    root=stage.GetPrimAtPath('/World/SourceSceneCandidate/Objects/'+name);self.assertTrue(root.HasAPI(UsdPhysics.RigidBodyAPI));self.assertFalse(UsdPhysics.RigidBodyAPI(root).GetKinematicEnabledAttr().Get())
    geometry=model['vessels'][name];walls=[p for p in root.GetChildren() if p.GetName().startswith('Wall')];self.assertEqual(len(walls),geometry['wall_count'])
    for wall in walls:
     matrix=np.asarray(UsdGeom.Xformable(wall).GetLocalTransformation()).T;size=UsdGeom.Cube(wall).GetSizeAttr().Get();normal=matrix[:3,0]/np.linalg.norm(matrix[:3,0]);inner_plane=float(normal@matrix[:3,3]-size*np.linalg.norm(matrix[:3,0])/2);self.assertAlmostEqual(inner_plane,geometry['inner_apothem_m'],places=7);self.assertAlmostEqual(float(size*np.linalg.norm(matrix[:3,2])),geometry['rim_z_m'],places=7)
    bottom=np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(str(root.GetPath())+'/Bottom')).GetLocalTransformation()).T;self.assertAlmostEqual(float(bottom[2,3]+abs(bottom[2,2])/2),geometry['inner_bottom_z_m'],places=7)
    bodies[name]={p.GetName():np.asarray(UsdGeom.Xformable(p).GetLocalTransformation()) for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Cube) and (name=='receiving_cup' or p.GetName()=='Bottom' or p.GetName().startswith('Wall'))}
   geometries.append(bodies)
  for name in ['pitcher','receiving_cup']:
   self.assertEqual(geometries[0][name].keys(),geometries[1][name].keys())
   for part in geometries[0][name]:np.testing.assert_array_equal(geometries[0][name][part],geometries[1][name][part])

if __name__=='__main__':unittest.main()
