"""Freeze observation-only fixes; leave drivers of live v3 batches unchanged."""
from pathlib import Path
import ast,difflib,hashlib,json

root=Path(__file__).resolve().parents[1];records=[]
for source_name,target_name in [
    ('measure_repair50_arctic_contact_isaac.py','measure_repair50_arctic_contact_v4_isaac.py'),
    ('measure_repair50_arctic_passive_brake_experiment_isaac.py','measure_repair50_arctic_passive_brake_contact_v4_isaac.py')]:
    source=root/'scripts'/source_name;target=source.with_name(target_name)
    original=source.read_text();text=original
    old="from scipy.spatial.transform import Rotation"
    assert text.count(old)==1;text=text.replace(old,old+'\nfrom measured_contact_slip import aggregate_normal_force_matrix,patch_slip')
    old="(a.output/'driver_snapshot.py').write_bytes(Path(__file__).read_bytes())"
    assert text.count(old)==1
    text=text.replace(old,old+"\nobserver_bytes=Path(__file__).with_name('measured_contact_slip.py').read_bytes()\n(a.output/'contact_observer_snapshot.py').write_bytes(observer_bytes)")
    old="    report['measurement_schema']='arctic_physical_state_v3'"
    assert text.count(old)==1
    text=text.replace(old,"    report['measurement_schema']='arctic_physical_state_v4'\n    report['contact_observer_sha256']=hashlib.sha256(observer_bytes).hexdigest()\n    report['normal_force_selection']='Absolute signed normal force; all declared sensor rows'\n    report['normal_force_aggregation']='Sum of per-sensor/filter resultant normal-force magnitudes'\n    report['contact_sensor_shapes']={}")
    old="                force=np.linalg.norm(np.asarray(body.get_contact_force_matrix(dt=step))[0],axis=-1)"
    assert text.count(old)==1
    text=text.replace(old,"                force_matrix=np.asarray(body.get_contact_force_matrix(dt=step))\n                force=aggregate_normal_force_matrix(force_matrix,len(filters))\n                report['contact_sensor_shapes'][name]=int(force_matrix.shape[0])")
    start=text.index('                    counts=np.asarray(counts)[0];starts=np.asarray(starts)[0]')
    end=text.index("                measured['contact_slip_speed_m_s'].append(slip)",start)
    replacement="""                    counts=np.asarray(counts);starts=np.asarray(starts)
                    for h,path in enumerate(paths):
                        j=lookup[path]
                        value,valid,_=patch_slip(normal_force,contact_points,contact_normals,counts,starts,h,
                            pos[0],rotation,old_p,old_r,observed_hand_p[j],observed_hand_r[j],previous_hand_p[j],previous_hand_r[j],step)
                        if valid:
                            side=0 if h<left_count else 1
                            slip[side]=max(slip[side],value);observed[side]=True
"""
    text=text[:start]+replacement+text[end:];ast.parse(text)
    assert not target.exists();target.write_text(text)
    assert source.read_text()==original
    diff=root/'reports/repair50_20261019'/f'{target.stem}.patch'
    diff.write_text(''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile=source.name,tofile=target.name)))
    records.append(dict(baseline=str(source),baseline_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        observer_v4=str(target),observer_v4_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),diff=str(diff),
        baseline_driver_modified=False,physics_parameters_or_reference_arrays_modified=False))
(root/'reports/repair50_20261019/contact_observer_v4_generation.json').write_text(json.dumps(dict(samples=records,
    rationale='Installed NVIDIA contact API documents signed normal forces; the old positive-only selection discarded actual negative-side patches. All-sensor aggregation also avoids omitting compound collider sensors.',
    old_reports_rewritten=False),indent=2))
print('Frozen two v4 observation drivers; original live-batch drivers untouched')
