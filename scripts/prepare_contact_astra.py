"""Prepare isolated live-control scripts from each exact archived implementation."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
ORDER = [603, 604, 615, 616, 617, 618, 601, 602, 611, 612, 613, 614, 177, 197, 116, 196]


def adapt_driver(text):
    # Keep every original controller calculation; add model gates at skill boundaries.
    text = text.replace('\r\n', '\n')
    text = text.replace('a=p.parse_args()', "p.add_argument('--planner-spool',required=True);a=p.parse_args()")
    begin = text.index('    def execute(')
    setup = '''    from v2d_contact_astra_policy import ContactPlanner, PolicyDone
    planner=ContactPlanner(a.planner_spool,spec)
    report['control_scope']='Astra supervision of authored contact skills; fixed dependency order; no learned motor policy'
    report['astra_decisions']=planner.decisions
    def astra_hold(seconds,label):
        global active_phase
        active_phase=label
        held=globals().get('last_joint_target',command).copy()
        for k in range(round(seconds/dt)):
            advance(held)
            if k%4==3:sample(label)
    def astra_observe():
        report['max_robot_furniture_contact_N']=max_furniture
        # Sampling follows simulated time only; do not duplicate timestamps on a pause.
        return trace[-1],frames[-1],report
    def astra_gate(label):
        planner.authorize(label,astra_observe,astra_hold)
'''
    text = text[:begin]+setup+text[begin:]
    marker='        active_phase=label\n'
    # Only instrument execute, not astra_hold.
    start=text.index('    def execute(')
    i=text.index(marker,start)
    text=text[:i]+"        astra_gate(label)\n"+text[i:]
    # Capture the exact latest commanded joint vector during any reference playback.
    start=text.index('    def advance(')
    i=text.index('\n        ',start)
    lineend=text.index('\n',i+1)
    text=text[:lineend]+"\n        global last_joint_target\n        last_joint_target=np.array(target,float).copy()"+text[lineend:]
    # Remove duplicate global introduced for headphone drivers.
    text=text.replace('global clock,max_furniture,furniture_peak,last_joint_target','global clock,max_furniture,furniture_peak')
    text=text.replace('        last_joint_target=np.array(target,float).copy()\n        last_joint_target=np.array(target,float).copy()', '        last_joint_target=np.array(target,float).copy()')
    if "active_phase=reference['phases']" in text:
        text=text.replace("];advance(q[0] if a.no_action else target)", "];astra_gate(active_phase);advance(q[0] if a.no_action else target)")
    elif "original_phase=reference['phases']" in text:
        text=text.replace('            advance(q[0] if a.no_action else target)\n            if i%4==3:sample(active_phase)',
                          '            astra_gate(active_phase)\n            advance(q[0] if a.no_action else target)\n            if i%4==3:sample(active_phase)')
    # Catch a deliberate stop around the whole manipulation, then score real final state.
    start=text.find("    plans=spec['contact_transfer']['plans']",text.index('    def execute('))
    if start < 0:start=text.index("    for plan in spec['contact_transfer']['plans']:")
    end=text.index('    result,config,data=score(',start)
    block=text[start:end]
    text=text[:start]+'    try:\n'+''.join('    '+line if line.strip() else line for line in block.splitlines(True))+'''    except PolicyDone:
        report['policy_stopped_early']=True
        astra_hold(1.,'astra_final_hold')
    planner.close('completed')
'''+text[end:]
    text=text.replace("    if 'trace' in globals():", "    if 'planner' in globals():\n        report['astra_decisions']=planner.decisions\n        planner.close('failed' if report.get('error') else 'completed')\n    if 'trace' in globals():")
    ast.parse(text)
    assert 'astra_gate(active_phase)' in text or 'joint_reference_replay' not in text
    return text


def prepare(number, destination, release_index=None, link_resources=False):
    release_index=release_index or ROOT/'motion_player/interaction/release_index.json'
    rows=json.loads(release_index.read_text())['rows']
    row=next(r for r in rows if r['number']==number)
    frozen=ROOT/row['output_root']/row['tag']/'tested_scripts'
    destination=destination.resolve()
    resources=['motion_player','supply_rack','success_check','persona_robot_bench']
    if link_resources:
        for name in resources:
            if not (ROOT/name).is_dir():raise FileNotFoundError(ROOT/name)
    destination.mkdir(parents=True,exist_ok=False)
    if link_resources:
        for name in resources:
            (destination/name).symlink_to(os.path.relpath(ROOT/name,destination),target_is_directory=True)
    legacy=destination/'work/persona-branch-review-20261008'
    legacy.mkdir(parents=True)
    (legacy/'success_check').symlink_to('../../success_check',target_is_directory=True)
    scripts=destination/'scripts';scripts.mkdir()
    for src in frozen.glob('*.py'):shutil.copy2(src,scripts/src.name)
    driver='experiment_headphone_contact.py' if number>=600 else 'experiment_contact_transfer.py'
    original=(scripts/driver).read_bytes()
    (scripts/driver).write_text(adapt_driver(original.decode()))
    common=['v2d_contact_astra_policy.py','astra_provider.py','motion_criteria.py','interaction_evidence.py','render_contact_astra.py',
            'score_contact_astra.py']
    for name in common:shutil.copy2(ROOT/'scripts'/name,scripts/name)
    # Evaluation uses the release's two explicitly separate scoring paths.
    score_helpers=destination/'score_helpers';score_helpers.mkdir()
    for name in ['interaction_scoring.py','object_state_conditions.py','interaction_geometry.py']:
        shutil.copy2(ROOT/'scripts'/name,score_helpers/name)
    if (scripts/'residue_projection.py').exists():shutil.copy2(scripts/'residue_projection.py',score_helpers/'residue_projection.py')
    manifest={'clip':number,'scene':row['scene'],'driver':driver,
        'release_index_sha256':hashlib.sha256(release_index.read_bytes()).hexdigest(),
        'linked_resources':resources if link_resources else [],
        'frozen_driver_sha256':hashlib.sha256(original).hexdigest(),
        'legacy_checker_path':'work/persona-branch-review-20261008/success_check -> ../../success_check',
        'control_scope':'Astra authorizes next authored stage, waits, or stops; dependency order and motor implementation remain authored.',
        'source_files':{str(p.relative_to(destination)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(destination.rglob('*.py'))}}
    (destination/'prepared.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);parser.add_argument('--clips',nargs='*',type=int,default=ORDER)
    parser.add_argument('--release-index',type=Path,help='Pinned release index; defaults to the current release')
    parser.add_argument('--link-resources',action='store_true',help='Link repository assets and checkers for execution on the same filesystem')
    args=parser.parse_args()
    for n in args.clips:print(json.dumps(prepare(n,args.out/f'clip_{n}',args.release_index,args.link_resources)))
