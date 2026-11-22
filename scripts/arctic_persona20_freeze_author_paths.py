"""Freeze exact CPU-author provenance bytes without changing executable worker.

The native7f producer does not execute these author files. This only makes
their immutable evidence paths portable across later mutable checkout edits.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
import arctic_persona_pilot as common


def freeze(candidate,out):
    root=Path(__file__).resolve().parents[1];source=json.loads((candidate/'g1_candidate.json').read_text())
    out.mkdir(parents=True,exist_ok=False);target=out/'candidate';target.mkdir();changes=[]
    def walk(value):
        if isinstance(value,list):return [walk(v) for v in value]
        if not isinstance(value,dict):return value
        if {'path','sha256'}<=set(value):
            p=Path(value['path'])
            if p.is_relative_to(root/'scripts') and p.suffix=='.py':
                common.verify(value);destination=out/'cpu_author_sources'/p.relative_to(root)
                destination.parent.mkdir(parents=True,exist_ok=True)
                if not destination.exists():shutil.copyfile(p,destination);destination.chmod(destination.stat().st_mode&~0o222)
                common.require(common.sha(destination)==value['sha256'],'CPU-author copy differs')
                new={**value,'path':str(destination.resolve())};changes.append({'original':value,'frozen':new});return new
        return {k:walk(v) for k,v in value.items()}
    frozen=walk(copy.deepcopy(source));common.require(changes,'No mutable author provenance to freeze')
    shutil.copyfile(candidate/source['scene'],target/source['scene']);common.require(common.sha(target/source['scene'])==source['scene_sha256'],'Scene changed')
    common.write(target/'g1_candidate.json',frozen)
    common.write(out/'author_path_closure.json',{'source':source['number'],'status':'EXACT_AUTHOR_PROVENANCE_BYTES_RELOCATED',
        'old_candidate':common.artifact(candidate/'g1_candidate.json'),'new_candidate':common.artifact(target/'g1_candidate.json'),
        'changes':changes,'scene_sha256_unchanged':source['scene_sha256'],'native_executable_worker_changed':False,
        'source_arrays_reset_object_support_motor_targets_and_criteria_changed':False,
        'new_models':0,'new_simulations':0,'code':common.artifact(Path(__file__))})
    print(json.dumps({'candidate':str(target),'exact_artifact_path_relocations':len(changes)}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();freeze(a.candidate.resolve(),a.out.resolve())
