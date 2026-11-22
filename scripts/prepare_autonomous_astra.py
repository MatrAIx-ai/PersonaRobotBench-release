"""Create an isolated skill-planning execution copy from the released physics driver."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
from prepare_contact_astra import prepare, ROOT, ORDER as CONTACT_ORDER
from v2d_source_user import source_user

ORDER = [*CONTACT_ORDER, 119]


def adapt_jar(text):
    text=text.replace("p.add_argument('--planner-spool',required=True)", "p.add_argument('--planner-spool',required=True)\np.add_argument('--persona',choices=['A','B'],required=True)\np.add_argument('--stress',choices=['none','short_motion_once'],default='none')")
    text=text.replace('from v2d_astra_policy import JarPlanner\nplanner=JarPlanner(args.planner_spool)','planner=None')
    start=text.index('    def decision(boundary,t):')
    end=text.index('    last=[f for f in trace',start)
    physics_start=text.index("            jp,jq=bodies['jar'].get_world_poses()",start)
    physics_end=text.index('            durations=',physics_start)
    physics=''.join(line[4:] if line.startswith('    ') else line for line in text[physics_start:physics_end].splitlines(True))
    replacement='''    clock=0.;sample_index=0
    def advance_autonomous(command,label):
        global clock,sample_index,phase_name,turn_angle,last_yaw,thread_initial,screw_active,previous_thread_pose,travel,angular,torque_local,force_local
        phase_name=label
'''+physics+'''        robot.set_joint_position_targets(command)
        sim.simulate(dt,clock);sim.fetch_results();clock+=dt;sample_index+=1
        if sample_index%4==0:
            frame=snapshot(clock);frame['phase']=label;trace.append(frame)
            measured_frames.append(measurement(clock))
            thread_trace.append({'t':clock,'angle_rad':float(turn_angle),'travel_m':float(travel),'engaged':screw_active,'phase':label})
    for _ in range(round(3./dt)):advance_autonomous(target,'initial_settle')
    initial_measurement=measured_frames[0]
    report['initial_state_ready']=bool(initial_measurement['measurements']['thread_engaged']['value'])
    from v2d_autonomous_jar import run as autonomous_run
    autonomous_run(globals())
'''
    text=text[:start]+replacement+text[end:]
    text=text.replace("('measurements.json',data)","('scorer_input.json',data),('measurements.json',measured_frames)")
    text=text.replace("    report['astra_decisions']=planner.decisions\n    planner.close('controller_error' if 'error' in report else 'completed')", "    if planner is not None:\n        report['astra_decisions']=planner.decisions\n        planner.close('controller_error' if 'error' in report else 'completed')\n    if 'measured_frames' in globals():(out/'measurements.json').write_text(json.dumps(measured_frames))")
    ast.parse(text)
    assert 'turn_batch_remaining=' in text  # unused old initialization is harmless
    assert "elif phase_name=='turn'" not in text
    return text


def adapt(text):
    text=text.replace('\r\n','\n')
    text=text.replace('a=p.parse_args()', "p.add_argument('--planner-spool',required=True);p.add_argument('--persona',choices=['A','B'],required=True);p.add_argument('--stress',choices=['none','short_motion_once'],default='none');a=p.parse_args()")
    start=text.index("    plans=spec['contact_transfer']['plans']",text.index('    def execute('))
    end=text.index('    result,config,data=score(',start)
    text=text[:start]+'''    from v2d_autonomous_contact import run as autonomous_run
    autonomous_run(globals())
'''+text[end:]
    text=text.replace("    if 'trace' in globals():", "    if 'planner' in globals():\n        report['astra_decisions']=planner.decisions\n        planner.close('failed' if report.get('error') else 'completed')\n    if 'trace' in globals():")
    ast.parse(text)
    assert "replay=spec['contact_transfer']" not in text
    assert 'astra_gate' not in text
    return text


def prepare_autonomous(number, destination, link_resources=False, profile_handoff=None):
    """Prepare the existing route, optionally freezing a source-profile handoff."""
    if number not in ORDER:
        raise ValueError(f'Clip {number} has no released autonomous contact adapter. '
                         'Repair/register its scene, controller and checker before launching Astra; '
                         'a source video or native replay is not an execution package.')
    raw = None
    if profile_handoff is not None:
        # Contact clips and the jar (119, v2d_autonomous_jar.jar_task) attach it before their first model request.
        from v2d_profile_handoff import load_public_handoff
        _, raw = load_public_handoff(profile_handoff, number, ROOT)
    manifest = _prepare_autonomous(number, destination, link_resources)
    if raw is not None:
        destination = Path(destination)
        (destination/'profile_policy_input.json').write_bytes(raw)
        shutil.copy2(ROOT/'scripts/v2d_profile_handoff.py', destination/'scripts/v2d_profile_handoff.py')
        # Freeze just this query's source binding. The contact route historically
        # has no manifests resource; do not depend on a mutable external tree.
        entry = next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==number)
        row = next(x for x in json.loads((ROOT/'manifests'/f"{entry['dataset']}.json").read_text())['samples']
                   if str(x['sample_id'])==str(entry['sample_id']))
        binding_root = destination/'profile_binding'
        (binding_root/'motion_player').mkdir(parents=True)
        (binding_root/'manifests').mkdir()
        (binding_root/'motion_player/index.json').write_text(json.dumps({'samples':[entry]},indent=2)+'\n')
        (binding_root/'manifests'/f"{entry['dataset']}.json").write_text(json.dumps({'samples':[row]},indent=2)+'\n')
        manifest['profile_handoff'] = {'file': 'profile_policy_input.json',
            'sha256': hashlib.sha256(raw).hexdigest(), 'scope': 'Source context only; independently authored A/B remains separate',
            'binding_files':{str(p.relative_to(binding_root)):hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in binding_root.rglob('*.json')}}
        manifest['source_files'] = {str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in sorted(destination.rglob('*.py'))}
        (destination/'prepared.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def _prepare_autonomous(number, destination, link_resources=False):
    if number==119:
        return prepare_jar(destination, link_resources=link_resources)
    manifest=prepare(number,destination,link_resources=link_resources)
    rows=json.loads((ROOT/'motion_player/interaction/release_index.json').read_text())['rows']
    row=next(r for r in rows if r['number']==number)
    frozen=ROOT/row['output_root']/row['tag']/'tested_scripts'/manifest['driver']
    (destination/'scripts'/manifest['driver']).write_text(adapt(frozen.read_text()))
    for name in ['v2d_autonomous_policy.py','v2d_autonomous_contact.py','score_autonomous_astra.py','v2d_autonomous_quality.py','review_camera.py']:
        shutil.copy2(ROOT/'scripts'/name,destination/'scripts'/name)
    scorer=destination/'scripts/score_contact_astra.py'
    scorer.write_text(scorer.read_text().replace('Astra supervising fixed authored skills','Astra choosing unordered physical skills, object order and parameters with measured failure feedback'))
    manifest['control_scope']='autonomous privileged-state skill planning and recovery; no next-stage gate, no joint reference playback; designed explicit persona A/B'
    # Frozen source-user conditioning input; the driver adds it to every model request.
    user=destination/'source_user.json'
    user.write_text(json.dumps(source_user(number,ROOT),indent=2,ensure_ascii=False)+'\n')
    manifest['source_user_sha256']=hashlib.sha256(user.read_bytes()).hexdigest()
    manifest['source_files']={str(p.relative_to(destination)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(destination.rglob('*.py'))}
    (destination/'prepared.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def prepare_jar(destination, link_resources=False):
    destination = destination.resolve()
    resources = ["motion_player", "supply_rack", "success_check", "persona_robot_bench", "manifests"]
    if link_resources:
        for name in resources:
            if not (ROOT / name).is_dir():
                raise FileNotFoundError(ROOT / name)
    rows=json.loads((ROOT/'motion_player/interaction/release_index.json').read_text())['rows']
    row=next(r for r in rows if r['number']==119)
    destination.mkdir(parents=True,exist_ok=False)
    if link_resources:
        for name in resources:
            (destination / name).symlink_to(os.path.relpath(ROOT / name, destination), target_is_directory=True)
    scripts=destination/'scripts';scripts.mkdir()
    frozen=ROOT/row['output_root']/row['tag']/'tested_scripts'
    for f in frozen.glob('*.py'):shutil.copy2(f,scripts/f.name)
    for name in ['v2d_autonomous_policy.py','v2d_autonomous_jar.py','v2d_contact_astra_policy.py','v2d_astra_policy.py','jar_clearance.py','score_contact_astra.py','score_autonomous_astra.py','v2d_autonomous_quality.py','motion_criteria.py','interaction_evidence.py','render_contact_astra.py','review_camera.py']:
        shutil.copy2(ROOT/'scripts'/name,scripts/name)
    driver='experiment_open_jar_astra.py'
    original=(ROOT/'scripts'/driver).read_bytes()
    (scripts/driver).write_text(adapt_jar(original.decode()))
    helpers=destination/'score_helpers';helpers.mkdir()
    for name in ['interaction_scoring.py','object_state_conditions.py','interaction_geometry.py']:shutil.copy2(ROOT/'scripts'/name,helpers/name)
    legacy=destination/'work/persona-branch-review-20261008';legacy.mkdir(parents=True)
    (legacy/'success_check').symlink_to('../../success_check',target_is_directory=True)
    manifest={'clip':119,'scene':row['scene'],'driver':driver,'output_root':'outputs/open_jar_friction',
              # Released native jar invocation: these enable thread/measurement
              # initialization and preserve its measured grip configuration.
              # Keep them in the package so every launcher uses the same setup.
              'driver_options':['--closure','.06','--force','1','--left-force','2',
                                '--left-closure','.09','--finger-damping','3',
                                '--duration','240','--hand-material','--hz','480',
                                '--gradient-close','--open','--cycles','24'],
              # Matches jar_task/AutonomousPlanner's existing native limit;
              # stopping the broker at 20 would strand request 21 before it.
              'max_model_requests':24,
              'linked_resources':resources if link_resources else [],
              'frozen_driver_sha256':hashlib.sha256(original).hexdigest(),
              'control_scope':'Autonomous Astra jar skills; immediate measured thread-release interruption; explicit persona A/B',
              'source_files':{str(p.relative_to(destination)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(destination.rglob('*.py'))}}
    (destination/'prepared.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--clips',nargs='+',type=int,default=ORDER);p.add_argument('--link-resources',action='store_true')
    p.add_argument('--profile-handoff', type=Path, help='Public persona_bridge policy_input.json for a single contact or jar (119) clip')
    a=p.parse_args()
    if a.profile_handoff and len(a.clips) != 1:p.error('--profile-handoff requires exactly one clip')
    for n in a.clips:print(json.dumps(prepare_autonomous(n,a.out/f'clip_{n}',a.link_resources,a.profile_handoff)))
