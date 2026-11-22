"""Freeze a vectorized collision broad phase; exact objective/audit unchanged."""
from pathlib import Path
import ast,difflib,hashlib,json
root=Path(__file__).resolve().parents[1]
baseline=root/'scripts/fit_repair50_bimanual_wrist_clearance_coal_v8_cs01.py'
target=root/'scripts/fit_repair50_bimanual_wrist_clearance_vector_v9_cs01.py'
assert not target.exists();before=baseline.read_text(encoding='utf-8');after=before
after=after.replace('    def transforms(q):\n        out=dict(body);',
    '    pose_cache=[None,None]\n    def transforms(q):\n        if pose_cache[0] is not None and np.array_equal(q,pose_cache[0]):return pose_cache[1]\n        out=dict(body);')
needle='        return out\n    def geometry(q):'
assert after.count(needle)==1
after=after.replace(needle,'        pose_cache[:]=[q.copy(),out]\n        return out\n    def geometry(q):')
start=after.index('    def residual(q):');end=after.index('    starts=',start)
replacement="""    geometry_shapes=moving+nearby
    shape_ids={shape['path']:i for i,shape in enumerate(geometry_shapes)}
    pair_ids=np.array([(shape_ids[x['path']],shape_ids[y['path']]) for x,y in pairs],dtype=int)
    def residual(q):
        world=geometry(q);poses=transforms(q)
        lows=np.array([world[s['path']][0].min(0) for s in geometry_shapes])
        highs=np.array([world[s['path']][0].max(0) for s in geometry_shapes])
        aidx,bidx=pair_ids.T
        # Identical 2mm sufficient-separation test, evaluated once per shape
        # and vectorized over pairs instead of recomputing all vertex extrema.
        far=(np.maximum(lows[bidx]-highs[aidx],lows[aidx]-highs[bidx])>.002).any(axis=1)
        result=np.zeros(len(pairs))
        for index in np.flatnonzero(~far):
            x,y=pairs[index]
            gap=distance(x['coal_geometry'],poses[x['owner']],y['coal_geometry'],poses[y['owner']])
            result[index]=2000*min(gap-.001,0.)
        return np.r_[result,.2*(q-base),.05*(q-(base if previous is None else previous))]
"""
after=after[:start]+replacement+after[end:]
after=after.replace("distance_method='Coal full convex GJK/EPA signed separation, including edge intersections; final independent LP audit retained'",
    "distance_method='Coal full convex GJK/EPA signed separation with equivalent vectorized AABB broad phase; final independent LP audit retained'")
ast.parse(after);target.write_text(after,encoding='utf-8')
out=root/'reports/repair50_20261019';diff=out/'bimanual_vectorized_v9.patch'
diff.write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile=baseline.name,tofile=target.name)),encoding='utf-8')
(out/'bimanual_vectorized_v9_generation.json').write_text(json.dumps(dict(baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),variant_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source_arrays_or_timestamps_modified=False,original_body23_modified=False,objective_clearance_m=.001,exact_LP_acceptance_tolerance_m=.0003,change='Cache duplicate FK call, compute each collider AABB once, vectorize the same per-pair sufficient separation test; no objective, bound or threshold change',baseline_job_stopped=False,diff=str(diff)),indent=2),encoding='utf-8')
print(target.name)
