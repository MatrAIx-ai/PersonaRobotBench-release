"""Freeze a full-convex clearance-objective variant; leave active v7 intact."""
from pathlib import Path
import ast, difflib, hashlib, json
root=Path(__file__).resolve().parents[1]
source=root/'scripts/fit_repair50_bimanual_wrist_clearance_cs01.py'
target=root/'scripts/fit_repair50_bimanual_wrist_clearance_coal_v8_cs01.py'
assert not target.exists();before=source.read_text(encoding='utf-8')
after=before.replace('from inferred_wrist_adapter import load_adapter, NAMES',
    'from inferred_wrist_adapter import load_adapter, NAMES\nfrom convex_signed_distance_coal import convex, distance\nimport coal')
after=after.replace("code=Path(__file__).read_bytes();(a.output/'fitter_snapshot.py').write_bytes(code)",
    "code=Path(__file__).read_bytes();(a.output/'fitter_snapshot.py').write_bytes(code)\nhelper=Path(__file__).with_name('convex_signed_distance_coal.py').read_bytes()\n(a.output/'convex_distance_helper_snapshot.py').write_bytes(helper)")
after=after.replace("moving=[s for s in shapes if s['side']];fixed=[s for s in shapes if not s['side']]",
    "for shape in shapes:shape['coal_geometry']=convex(shape['vertices'])\nmoving=[s for s in shapes if s['side']];fixed=[s for s in shapes if not s['side']]")
start=after.index('    def residual(q):');end=after.index('    starts=',start)
replacement="""    def residual(q):
        world=geometry(q);poses=transforms(q);result=[]
        for x,y in pairs:
            xv=world[x['path']][0];yv=world[y['path']][0]
            if (np.maximum(yv.min(0)-xv.max(0),xv.min(0)-yv.max(0))>.002).any():
                result.append(0.);continue
            gap=distance(x['coal_geometry'],poses[x['owner']],y['coal_geometry'],poses[y['owner']])
            result.append(2000*min(gap-.001,0.))
        return np.r_[result,.2*(q-base),.05*(q-(base if previous is None else previous))]
"""
after=after[:start]+replacement+after[end:]
after=after.replace("morphology_projection=dict(goal='Joint bimanual hand/body clearance only; no objects or task outcomes',",
    "convex_distance_helper_sha256=hashlib.sha256(helper).hexdigest(),\n    morphology_projection=dict(distance_method='Coal full convex GJK/EPA signed separation, including edge intersections; final independent LP audit retained',coal_version=getattr(coal,'__version__','unknown'),goal='Joint bimanual hand/body clearance only; no objects or task outcomes',")
ast.parse(after);target.write_text(after,encoding='utf-8')
out=root/'reports/repair50_20261019';diff=out/'bimanual_coal_v8.patch'
diff.write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile=source.name,tofile=target.name)),encoding='utf-8')
(out/'bimanual_coal_v8_generation.json').write_text(json.dumps(dict(baseline_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),variant_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source_arrays_or_timestamps_modified=False,original_23_body_joint_references_modified=False,object_or_task_goals_used=False,change='Replace vertex-only guidance with full convex signed distances; retain exact LP acceptance audit',diff=str(diff)),indent=2),encoding='utf-8')
print(target.name)
