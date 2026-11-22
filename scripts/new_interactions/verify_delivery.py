"""Read-only portable check of collected simulator evidence and delivered files."""
import gzip,hashlib,json
from pathlib import Path
from scripts.new_interactions.catalog import catalogue
from scripts.new_interactions.logic import InteractionLogic
from scripts.repository_paths import repository_path
ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify_source(name, captured_sha):
    # Resolve task relocations without changing the captured bytes or hash.
    path=repository_path(name, ROOT)
    assert path.is_file(), f'Captured source is unavailable: {name}'
    if digest(path)==captured_sha:return
    archived=ROOT/'docs/new_interactions/captured_sources'/(captured_sha+'.txt')
    if archived.is_file():
        assert digest(archived)==captured_sha,name
        return 'historical'
    migrations=read(ROOT/'docs/new_interactions/numbering_migration.json')['files']
    assert name in migrations, f'Captured source changed; fresh evidence or a verified migration record is required: {name}'
    migration=migrations[name]
    assert migration['capture_sha256']==captured_sha
    assert digest(path)==migration['current_sha256'], f'Source changed after the recorded numbering migration: {name}'
    original=path.read_text()
    for edit in reversed(migration['reverse_edits']):
        assert original[edit['start']:edit['end']]==edit['replacement'],name
        original=original[:edit['start']]+edit['original']+original[edit['end']:]
    assert hashlib.sha256(original.encode()).hexdigest()==captured_sha,name

def main():
    count=0;episodes=0;historical=set();designs=catalogue()
    for c in designs:
        folder=repository_path('tasks/'+c['scene_name'], ROOT);r=read(folder/'runtime_smoke.json');logic=InteractionLogic(folder)
        assert r['status']=='passed' and r['manipulation_completion_validated'] is False
        assert r['reset_max_numeric_difference']<1e-6
        for name,sha in r['source_sha256'].items():
            if verify_source(name,sha)=='historical':historical.add(c['scene_name'])
        for name,sha in r['artifacts'].items():
            p=(folder/name).resolve();assert p.is_relative_to(folder) and digest(p)==sha,name;count+=1
        for case in r['cases']:
            episodes+=1
            persona=case['persona'];trace=read(folder/'records'/f'{persona}_trace.json.gz');contacts=read(folder/'records'/f'{persona}_contacts.json.gz')
            actual=logic.score_trace(trace,contacts,persona)
            assert actual['success'] is False and actual['checks']==case['score']['checks']
            assert len(trace)==121 and abs(trace[-1]['time_s']-1.)<1e-5
            assert case['camera_stats']['physics_steps_added']==0 and case['camera_stats']['captures']>=2
            assert case['owned_rgb'] and case['robot_joints']==43
            assert abs(case['final_joint_rad']-case['initial_joint_rad'])>.025
            count+=1
        if c.get('task_revision',1)>=2:
            component=folder/'component_checks';probe=read(component/'component_probe.json')
            assert probe['status']=='passed' and probe['task_revision']==c['task_revision']
            for name,sha in probe['source_sha256'].items():
                assert verify_source(name,sha)!='historical',name
            for name,sha in probe['artifacts'].items():
                path=(component/name).resolve()
                assert path.is_relative_to(component) and digest(path)==sha,name
            for case in probe['cases']:
                assert case['component_pass'] and case['robot_task_success'] is False and case['setup_assist']
                assert not logic.score_trace(read(component/(case['persona']+'_trace.json.gz')),read(component/(case['persona']+'_contacts.json.gz')),case['persona'])['success']
        for name in ('FOR_DOC.md','README.md','validation.json'):assert (folder/name).is_file()
    print(json.dumps(dict(status='passed',tasks=len(designs),actual_smoke_episodes=episodes,artifact_and_episode_checks=count,historical_source_tasks=sorted(historical),scope='Environment/API validation; no robot completion policy'),indent=2))
if __name__=='__main__':main()
