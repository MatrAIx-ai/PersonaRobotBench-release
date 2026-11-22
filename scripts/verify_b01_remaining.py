"""Recheck authored B01 evidence, strict criteria, material geometry and replays.

This checks recorded state and provenance. It does not calibrate material physics
or validate source motion/persona. Tap crossings and plate slip were sampled at
60 Hz online; particle snapshots are 15 Hz and rigid velocities were not saved.
Their recorded signals are checked, not claimed independently reconstructed.
"""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import numpy as np
from b01_task_catalog import CONTACT_IDS, task_group
from summarize_b01 import summarize, digest

MODULES = dict(take_plate='b01_plate', clean_plate='b01_clean', slice_bread='b01_bread',
               pour_water='b01_pour', turn_on_tap='b01_tap', turn_off_tap='b01_tap',
               dry_hand='b01_dry', spread_jelly='b01_spread')


def read(path):return json.loads(Path(path).read_text())


def require(value, message):
    if not value:raise ValueError(message)


def close(a, b, message):
    require(np.allclose(a, b, atol=1e-9, rtol=1e-7), message)


def check_episode(episode, rendered=False):
    episode = Path(episode);e = episode/'job/evidence'
    report = read(e/'verification.json');spec = read(e/'scene.json')
    frames = read(e/'measurements.json');trace = read(e/'trace.json');data = read(e/'checker_input.json')
    require(report['status'] == 'EXECUTED' and not report.get('error'), 'Execution failed')
    for relative, expected in read(episode/'job/prepared.json')['source_files'].items():
        path = episode/'job'/relative
        require(path.resolve().is_relative_to((episode/'job').resolve()) and digest(path) == expected, 'Frozen source changed')
    execution = read(episode/'execution.json')
    require(execution['driver_exit'] == 0 and execution['frozen_source_hashes_intact'], 'Driver failed or source changed')
    require(len(trace) == len(frames), 'Trace/measurement lengths differ')
    close([r['t'] for r in trace], [r['t'] for r in frames], 'Trace/measurement clocks differ')
    require(np.all(np.diff([r['t'] for r in trace]) > 0), 'Nonmonotonic clock')
    for name in ['positions','quaternions_wxyz','robot_q']:
        require(np.isfinite(np.array([r[name] for r in trace])).all(), 'Nonfinite '+name)
    for key in ['object_pose_updates_after_reset','external_object_forces','robot_object_constraints']:
        require(report[key] == 0, 'Unexpected object control: '+key)
    group = spec['task_group'];module = importlib.import_module(MODULES[group])
    env = object.__new__(module.TaskEnvironment)
    env.spec = spec;env.initial = data['initial'];env.frames = frames
    env.contact_impulse = report['contact_impulse_Ns']
    if group == 'take_plate':env.grasp_reference = None
    if 'reservoir_fraction' in trace[-1]:env.reservoir_fraction = trace[-1]['reservoir_fraction']
    outcome, bound, replayed_input = env.check()
    require(outcome == report['task_checker'], 'Strict checker replay differs')
    require(bound == read(e/'checker_config.json'), 'Bound criteria differ')
    require(replayed_input == data, 'Checker input differs')
    for row, frame in zip(trace, frames):
        m = frame['measurements']
        if group == 'take_plate':
            forces = row['contact_forces_N']
            close(sum(forces[:2]), m['hand_contact_force']['value'], 'Grasp force differs')
            close(forces[2], m['support_contact_force']['value'], 'Support force differs')
            require(row['grasp_reference_latched'] == bool(min(forces[:2]) >= .5), 'Opposed contact mismatch')
            env.plate = SimpleNamespace(get_contact_force_matrix=lambda **kw: np.array([[[f,0,0] for f in forces]]))
            state = {p:dict(position=np.array(row['positions'][j]),quaternion=np.array(row['quaternions_wxyz'][j]),velocity=np.zeros(6))
                     for j,p in enumerate(spec['tracked_paths'])}
            reconstructed,_ = env.measure(state)
            for k in ['hand_object_translation_drift','hand_object_rotation_drift','support_clearance']:
                close(reconstructed[k]['value'],m[k]['value'],'Plate pose geometry differs')
        elif group == 'clean_plate':
            from components_spread_clean_metrics import cleaning
            points = np.array([row['positions'][spec['tracked_paths'].index(p)] for p in spec['dirt_paths']])
            metrics = cleaning(points, [.5,0], module.TOP)
            require(metrics == row['metrics'], 'Recorded residue geometry differs')
            for k,v in metrics.items():
                if k != 'finite':close(v, m[k]['value'], 'Residue signal differs')
        elif group == 'slice_bread':
            require(row['material'] == m['cut_state']['value'], 'Bread topology signal differs')
            if row['bond_broken']:
                require(any(x['joint_path'] == module.BOND for x in report['material_break_events']), 'No physical fracture event')
            env.observer = SimpleNamespace(events=[x for x in report['material_break_events'] if x['t']<=row['t']+1e-9])
            state = {p:dict(position=np.array(row['positions'][j]),quaternion=np.array(row['quaternions_wxyz'][j]))
                     for j,p in enumerate(spec['tracked_paths'])}
            reconstructed,_ = env.measure(state)
            require(reconstructed == m,'Bread fracture time or measured geometry differs')
        elif group in ('turn_on_tap','turn_off_tap'):
            close(row['signed_crossings_in_window']*spec['particle_volume_m3']/.5,
                  m['outlet_flow']['value'], 'Recorded crossing rate differs')
    particle_path = e/'trace_particles.npz';particle_frames = 0
    if particle_path.exists():
        with np.load(particle_path, allow_pickle=False) as raw:
            positions = raw['positions'];times = raw['times'];ids = raw['particle_ids']
        require(np.array_equal(ids,np.arange(spec['particle_count'])), 'Particle IDs differ')
        require(positions.shape == (len(times),len(ids),3) and np.isfinite(positions).all(), 'Invalid particle state')
        require(report['particle_pose_updates_after_reset'] == report['particle_creation_or_deletion_after_reset'] == 0, 'Material state commanded')
        fresh = [(r,f) for r,f in zip(trace,frames) if r['particle_frame_fresh']]
        require(len(fresh) == len(times), 'Particle/rigid frame count differs')
        for i,(row,frame) in enumerate(fresh):
            require(row['particle_frame_index'] == i, 'Particle frame index differs')
            close(row['t'],times[i],'Particle/rigid clocks differ')
            p = positions[i];m = frame['measurements']
            if group == 'dry_hand':
                n = int(((abs(p[:,0]-.5)<=.038)&(abs(p[:,1])<=.048)&(p[:,2]>=module.TOP-.0006)).sum())
                close(n*spec['particle_mass_kg'],m['surface_water_mass']['value'],'Residual hand water differs')
            elif group == 'spread_jelly':
                from components_spread_clean_metrics import spreading
                values = spreading(p,[.5,0],module.TOP,spec['particle_volume_m3'])
                for k in ['coverage_fraction','thickness_cv']:
                    close(values[k],m[k]['value'],'Spread geometry differs')
            elif group == 'pour_water':
                from pour_water_scoring import quantities
                poses = {}
                for name,path in [('pitcher',module.PITCHER),('receiving_cup',module.CUP)]:
                    j = spec['tracked_paths'].index(path)
                    poses[name] = (row['positions'][j],row['quaternions_wxyz'][j])
                volumes = quantities(p,poses,spec['water_model'])
                for key,name in [('cup_volume','receiving_cup'),('pitcher_volume','pitcher'),('spill_volume','spill_volume')]:
                    close(volumes[name],m[key]['value'],'Measured water inventory differs')
            else:
                reservoir = ((abs(p[:,0]-.5)<.061)&(abs(p[:,1])<.061)&(p[:,2]>=module.BOTTOM-.003)).mean()
                close(reservoir,row['reservoir_fraction'],'Reservoir quantity differs')
        particle_frames = len(times)
    result = dict(clip=spec['number'],task=outcome['outcome'],criteria_origin=report['criteria_origin'],
                  episode=str(episode),measured_frames=len(trace),particle_frames=particle_frames,
                  report_sha256=digest(e/'verification.json'),trace_sha256=digest(e/'trace.json'),
                  particle_trace_sha256=digest(particle_path) if particle_path.exists() else None)
    result['evidence_sha256'] = {p.name:digest(p) for p in e.iterdir() if p.is_file()}
    if rendered:
        replay = episode/'replay01';manifest = read(replay/'render_manifest.json')
        require(manifest['trace_sha256'] == result['trace_sha256'] and manifest['report_sha256'] == result['report_sha256'], 'Replay inputs changed')
        require(manifest['renderer_sha256'] == digest(episode/'job/scripts/components_remaining_render.py'), 'Renderer changed')
        if manifest.get('particle_trace_sha256'):
            require(manifest['particle_trace_sha256'] == result['particle_trace_sha256'], 'Replay particle input changed')
        result['render_manifest_has_particle_hash'] = bool(manifest.get('particle_trace_sha256'))
        probe = json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
            '-show_entries','stream=width,height,nb_read_frames,duration','-of','json',str(replay/'replay.mp4')]))['streams'][0]
        require((probe['width'],probe['height'],int(probe['nb_read_frames'])) == (960,720,72), 'Invalid replay frames')
        close(float(probe['duration']),manifest['playback_seconds'],'Replay duration differs')
        result.update(decoded_frames=int(probe['nb_read_frames']),replay_sha256=digest(replay/'replay.mp4'))
    return result


def verify(batches, allow_partial=False):
    rows=[];controls=[];groups={};numbers=[]
    for batch in batches:
        batch=Path(batch);jobs=read(batch)
        require(jobs['phase']=='astra','Control cannot count as Astra')
        control_rows=read(batch.with_name('controls.json'))['rows']
        for row in control_rows:
            episode=Path(row['episode'])
            require(digest(episode/'job/evidence/verification.json')==row['report_sha256'],'Control report changed')
            result=check_episode(episode,rendered=row['mode']=='reference')
            require(result['task']==('PASS' if row['mode']=='reference' else 'FAIL'),'Unexpected control outcome')
            controls.append(dict(**result,mode=row['mode']))
            groups.setdefault((str(batch),row['task_group']),[]).append(episode)
        require(all(not r.get('error') for r in jobs['rows']),'Batch has errors')
        summarize([r['episode'] for r in jobs['rows']])
        for row in jobs['rows']:
            numbers.append(row['clip']);episode=Path(row['episode']);group=task_group(row['clip'])
            require(digest(episode/'job/evidence/verification.json')==row['report_sha256'],'Batch report changed')
            references=groups[(str(batch),group)]
            require(len(references)==3,'Missing positive/negative controls')
            files=['evidence/initial.usda','scripts/b01_physics.py','scripts/'+MODULES[group]+'.py','scripts/interaction_scoring.py']
            if (episode/'job/evidence/trace_particles.npz').exists():files.append('scripts/b01_particles.py')
            for reference in references:
                for name in files:require(digest(episode/'job'/name)==digest(reference/'job'/name),'Model/control scene or physics differs: '+name)
            result=check_episode(episode,rendered=True)
            require(result['task']==row['task'],'Batch outcome differs')
            rows.append(result)
    require(len(numbers)==len(set(numbers)),'Duplicate sample IDs')
    require(set(numbers)<=set(CONTACT_IDS),'Unregistered ID')
    if not allow_partial:require(set(numbers)==set(CONTACT_IDS),'Incomplete 21-ID batch')
    return dict(status='PASS_EVIDENCE_AND_MEASURED_STATE_RECHECK',full_batch=not allow_partial,
                scope=__doc__,rows=rows,controls=controls)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,action='append',required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--allow-partial',action='store_true')
    a=p.parse_args();result=verify(a.batch,a.allow_partial)
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],ids=len(result['rows']),controls=len(result['controls']))))


if __name__=='__main__':main()
