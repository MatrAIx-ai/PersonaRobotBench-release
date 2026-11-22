"""Publish metrics only. Original/derived NTU trajectory arrays stay private."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--no-action',type=Path);a=p.parse_args();rows=[]
for file in sorted(a.input.glob('*/report.json')):
    report=json.loads(file.read_text())
    for row in report['samples']:
        keep=['number','task_group','physics_status','task_outcome','motion_similarity','task_and_retention_pass','source_archive_unchanged',
              'source_motion_sha256','scene_sha256','config_sha256','base_mode','source_fingers_observed','command_limit_clip_steps','failed_checks','checks','metrics','error']
        rows.append({k:row[k] for k in keep if k in row})
assert len(rows)==len({r['number'] for r in rows}),'Duplicate numbered clip'
rows.sort(key=lambda r:r['number']);groups=[]
for group in sorted({r['task_group'] for r in rows}):
    members=[r for r in rows if r['task_group']==group];groups.append({'task_group':group,'clips':len(members),'physics_pass':sum(r['physics_status']=='PASS' for r in members),
        'similarity_measured':sum(r.get('motion_similarity',{}).get('status')=='COMPARED' for r in members),'task_pass':sum(r['task_outcome']=='PASS' for r in members),
        'retention_pass':sum(r.get('motion_similarity',{}).get('retention_gate_pass',False) for r in members)})
out={'scope':'Mobile real joint-reference controller with dynamic object scoring; no learned-policy success claim',
     'source_distribution':'NTU original and derived trajectories/media remain private; this report contains metrics only',
     'motion_similarity_definition':'17shared waist/arm joint samples within10degrees at original elapsed time; RMSE/wrist/root/duration checks reported separately; no DTW',
     'finger_similarity':'Not available: NTU source has no finger observations; neutral Dex3 is an explicit derived adapter',
     'threshold_origin':'AUTHORED_REVIEWABLE_V1; human semantic review pending; no upstream sports success labels',
     'groups':groups,'samples':rows,'clips':len(rows),'task_pass_count':sum(r['task_outcome']=='PASS' for r in rows)}
if a.no_action:
    negatives=[]
    for f in a.no_action.glob('*/report.json'):
        negatives.extend(json.loads(f.read_text())['samples'])
    out['frozen_controls']=[{k:r[k] for k in ['number','physics_status','task_outcome','failed_checks'] if k in r} for r in negatives]
    out['frozen_control_check']='PASS' if len(negatives)==4 and all(r['physics_status']=='PASS' and r['task_outcome']=='FAIL' for r in negatives) else 'INCOMPLETE_OR_FAIL'
a.output.mkdir(parents=True,exist_ok=True);(a.output/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
lines=['# Four sports tasks: physical outcome and original-motion fidelity','',
 'Mobile G1 reference-controller diagnostics, not successful learned-policy trials. Thresholds are authored and require semantic review. Source and derived NTU arrays remain private.','',
 '| Clip | Task | Object outcome | Similarity within10° (%) | Body RMSE (°) | World wrist RMS (cm) | Root RMS (cm) | Root max rotation error (°) | Retention gate |',
 '|---:|---|---|---:|---:|---:|---:|---:|---|']
for r in rows:
    m=r.get('motion_similarity',{});v=lambda k:f'{m[k]:.2f}' if k in m else 'N/A'
    lines.append(f"| {r['number']} | {r['task_group']} | {r['task_outcome']} | {v('similarity_percent')} | {v('upper_body_rmse_deg')} | {v('world_wrist_rms_cm')} | {v('root_translation_rms_cm')} | {v('root_rotation_max_deg')} | {'PASS' if m.get('retention_gate_pass') else ('FAIL' if m.get('status')=='COMPARED' else 'NOT_MEASURED')} |")
(a.output/'review.md').write_text('\n'.join(lines)+'\n');print(json.dumps(groups))
