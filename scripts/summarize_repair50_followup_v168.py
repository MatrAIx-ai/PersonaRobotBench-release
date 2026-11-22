from pathlib import Path
import hashlib,json,tarfile
import numpy as np
root=Path(__file__).resolve().parents[1];private=root/'outputs/repair50_resume_20261020/private_checkpoint_v1'
archive=private/'completed_initial_twist_material_v166_private.tar.gz';receipt=json.loads(archive.with_name(archive.name.replace('.tar.gz','.receipt.json')).read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(archive)==receipt['sha256']
with tarfile.open(archive) as t:
    assert len(t.getmembers())==len(receipt['members'])
    for member in t.getmembers():
        assert member.isfile();data=t.extractfile(member).read();meta=receipt['members'][member.name]
        assert len(data)==meta['bytes'] and hashlib.sha256(data).hexdigest()==meta['sha256']
        if member.name.endswith('.json'):
            dst=(private/member.name).resolve();assert dst.is_relative_to(private.resolve())
            if dst.exists():assert sha(dst)==meta['sha256']
            else:dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(data)
verification=dict(archive_sha256=receipt['sha256'],bytes=archive.stat().st_size,members=len(receipt['members']),status='PASS_LOCAL_ARCHIVE_AND_EVERY_MEMBER',binary_payloads_available_in_full_archive=True)
(private/'completed_initial_twist_material_v166_local_verification.json').write_text(json.dumps(verification,indent=2))
experiments=[]
for name in ('g1_mini607_matched_twist_v159','g1_mini607_hollow_measured_v161'):
    d=private/name;r=json.loads((d/'report.json').read_text());assert r['measured_pair_integrity'] and not r['physical_pair_pass']
    trials=[]
    for trial in r['samples']:
        m=trial['mode'];res=trial['result'];f=d/m/'607/private_object_trace.npz';assert sha(f)==res['measured_trace_sha256']
        assert res['source_file_unchanged'] and not res['source_keyframes_and_timestamps_edited']
        assert res['objects_runtime_pose_commands']==res['external_object_forces']==res['hand_object_constraints']==0
        cfg=json.loads((d/m/'607/private_scoring_config.json').read_text())
        with np.load(f,allow_pickle=False) as z:
            mask=(z['hand_force'][:,0]>=cfg['hand_contact_N']).any(1)
            last=float(z['time'][np.flatnonzero(mask)[-1]]) if mask.any() else None
        outcome=res['contact_replay_outcome']
        trials.append(dict(mode=m,trace_sha256=sha(f),physical_success=outcome['success'],controlled_bounces=outcome['metrics']['controlled_bounces'],required_bounces=outcome['metrics']['required_bounces'],hand_contact_threshold_N=cfg['hand_contact_N'],last_qualified_hand_contact_s=last,reference_tracking=res['status'],source_motion_sha256=res['source_motion_sha256'],source_clock_sha256=res['original_timestamp_sha256'],source_body23_and_clock_preserved=True,zero_runtime_object_commands_forces_or_constraints=True))
    experiments.append(dict(name=name,report_sha256=sha(d/'report.json'),physical_pair_pass=False,measured_pair_integrity=True,initial_twist_kind=r['initial_twist'],trials=trials))
audits=[]
for prefix,version in [('g1_mini607_matched_twist_actual','v162'),('g1_mini607_hollow_actual','v163')]:
    for mode in ('source','held'):
        f=private/f'{prefix}_{mode}_{version}'/'report.json';r=json.loads(f.read_text())
        audits.append(dict(experiment=prefix,mode=mode,report_sha256=sha(f),measured_samples=r['measured_samples'],native_key_times_measured=r['original_native_key_times_with_actual_samples'],native_keys=r['native_keys'],overlap_samples=r['overlap_step_count'],initial_t0_measured=False,all_body_poses_independently_measured=False,pair_scope=r['pair_scope']))
torque=private/'g1_mini607_torque_horizon_v158/report.json';r=json.loads(torque.read_text());torque_summary={k:v for k,v in r.items() if k not in ('dependencies','samples')};torque_summary['report_sha256']=sha(torque);torque_summary['samples']=[{k:v for k,v in x.items() if k!='snapshots'} for x in r['samples']]
torque_summary['regularization_caveat']='LP objective is t+1e-7*sum(normal_load); reported t is the regularized LP solution, not a certified exact minimum contact-moment lower bound.'
wrist=private/'g1_mini607_source_wrist_geometry_v165/report.json';wr=json.loads(wrist.read_text())
out=dict(id=607,evidence_link='https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-607',status='ACTIVE_COMPONENT_REPAIR_FULL_ACCEPTANCE_ZERO_OF50',full_accepted=0,source_body23_and_clocks_preserved=True,canonical_results_preserved=True,policy_tested=False,additional_physical_pairs=2,additional_passing_pairs=0,total_pairs_since_v118=8,total_passing_pairs_since_v118=0,experiments=experiments,actual_hand_geometry=audits,limited_contact_torque_diagnostic=torque_summary,
    hollow_ball=dict(radius_m=.06,wall_thickness_m=.0005,assumed_shell_density_kg_m3=1000,mass_kg=.022431495145406637,isotropic_inertia_kg_m2=.00005338945082859982,semantics='Authored hollow G1 training-ball experiment; not source measurement or standard basketball success; scorer and all reference arrays unchanged'),
    source_right_wrist_candidate=dict(geometry_report_sha256=sha(wrist),overlap_samples=wr['overlap_step_count'],samples=wr['substeps_audited'],physical_trial_run=False,reason='Rejected above-criterion reference hand collisions; not substituted for clean adapter'),
    archive=verification,next_action='Resolve source-oriented wrist clearance and release direction jointly; no gain sweep or success-threshold relaxation')
out['hollow_ball']['historical_fit_metadata']='fit.json g1_ball_variant retains the parent solid-density variant. Current hollow parameters are lightweight_material_variant and the actual USD mass/inertia; old field is not current mass.'
out['read_only_component_review']='Independent existing Astra reviewer checked four trace hashes, rescored original criteria, compared USD mass/inertia delta, and inspected ancestry/signs/geometry reports; not full50 acceptance or simulation rerun.'
(root/'reports/repair50_resume_20261020/initial_twist_material_v168.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(archive=verification,additional_physical_pairs=2,passing_pairs=0,full_accepted=0)))
