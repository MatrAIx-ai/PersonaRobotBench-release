"""Create a frozen table-mounted support variant; preserve prior measurements."""
from pathlib import Path
import argparse, ast, difflib, hashlib, json
p=argparse.ArgumentParser();p.add_argument('--passive-brake',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[1]
baseline=root/'scripts'/('measure_repair50_arctic_passive_brake_contact_v4_isaac.py' if a.passive_brake else 'measure_repair50_arctic_contact_v4_isaac.py')
target=root/'scripts'/('measure_repair50_arctic_table_mounted_passive_brake_v5_isaac.py' if a.passive_brake else 'measure_repair50_arctic_table_mounted_v5_isaac.py')
assert not target.exists()
before=baseline.read_text(encoding='utf-8')
old="""        for name,center,size in pieces:
            path='/World/SupportTable/'+name"""
new="""        mounting_z=0.
        if a.secondary_support_table:
            mounting=json.loads(a.secondary_support_table.read_text())
            assert mounting['status']=='CLEAR_ALL_FRAME_SUPPORT_CANDIDATE' and mounting['additional_workbench_audit']
            mounting_z=float(mounting['candidate']['top_height_m'])
            assert 0<mounting_z<height-thickness
            # A tabletop riser ends at the workbench surface. Its former floor
            # foot and below-table stem are removed, not hidden/disabled.
            pieces=[pieces[0],('Pedestal',
                [*xy,(mounting_z+height-thickness)/2],
                [leg,leg,height-thickness-mounting_z])]
        for name,center,size in pieces:
            path='/World/SupportTable/'+name"""
assert before.count(old)==1
after=before.replace(old,new)
old_report="""        report['stationary_support']={'config_sha256':hashlib.sha256(a.support_table.read_bytes()).hexdigest(),'spec':spec,
                                     'task_success':'NOT_VALIDATED','source_hand_clearance':support['hand_clearance_method']}"""
new_report=old_report+"""
        report['authored_table_mounted_riser']={
            'enabled':bool(mounting_z),'base_height_m':mounting_z,
            'former_floor_foot_removed':bool(mounting_z),
            'below_workbench_stem_removed':bool(mounting_z),
            'unchanged_above_bench_top_and_stem_geometry':True,
            'physical_success':'NOT_VALIDATED','source_motion_or_clock_modified':False}
"""
assert after.count(old_report)==1
after=after.replace(old_report,new_report)
ast.parse(after);target.write_text(after,encoding='utf-8')
out=root/'reports/repair50_20261019'
label='table_mounted_passive_brake_v5' if a.passive_brake else 'table_mounted_riser_v5'
diff=out/(label+'.patch')
diff.write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile=baseline.name,tofile=target.name)),encoding='utf-8')
report=dict(baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
    variant_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    baseline_driver_modified=False,source_arrays_or_timestamps_modified=False,
    change='Clip static support stem to workbench height and remove its old floor foot; table-mounted riser, no attachments or object commands',
    physical_revalidation='REQUIRED',diff=str(diff))
(out/(label+'_generation.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
