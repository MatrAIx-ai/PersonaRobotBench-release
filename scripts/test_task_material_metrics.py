"""Check missing-evidence handling and coordinate invariance of material metrics."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from task_material_metrics import water_quantities,peeled_fraction,slice_components,bread_coverage

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'motion_player/task_models/groups'
peel=json.loads((folder/'peel_cucumber/scene.json').read_text())
cut=json.loads((folder/'slice_cucumber/scene.json').read_text())
for fn,spec in [(peeled_fraction,peel),(slice_components,cut)]:
    try:fn(spec,None)
    except ValueError:pass
    else:raise AssertionError('Missing break measurements accepted')
assert peeled_fraction(peel,[])==0
assert slice_components(cut,[])['pieces']==1
assert slice_components(cut,[b['path'] for b in cut['material_bonds']])['uncut_fraction']==0
poses={'pitcher':([0,0,0],[1,0,0,0]),'receiving_cup':([.3,0,0],[1,0,0,0])}
points=np.array([[0,0,.02],[.3,0,.02],[1,0,0]])
before=water_quantities(points,poses,1.)
rotation=Rotation.from_euler('z',.7);shift=np.array([2,3,.8]);q=rotation.as_quat();wxyz=[q[3],*q[:3]]
after=water_quantities(rotation.apply(points)+shift,{name:(rotation.apply(p)+shift,wxyz) for name,(p,_) in poses.items()},1.)
assert before==after and before['spill_volume_ml']==1.
try:water_quantities(points,{'pitcher':poses['pitcher'],'receiving_cup':poses['pitcher']},1.)
except ValueError:pass
else:raise AssertionError('Overlapping volume counted twice')
assert bread_coverage([[1,0,0]],([0,0,0],[1,0,0,0]),1.)['coverage_fraction']==0
print('MATERIAL_METRICS_PASS: missing evidence rejected, invariant containment, no double count, off-bread material excluded')
