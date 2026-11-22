"""Fresh anchor/target USD and reset comparison on CPU; no outcome transfer."""
import argparse
import copy
import hashlib
from pathlib import Path
import tempfile

import native_articulated_source_equivalence as equivalent
from native_articulated505_qualification import read,sha,write_new,validate_manifest
import components_articulated_g1 as native
from components_articulated_g1_astra import public_spec


def normalized_stage_hash(path):
    raw=path.read_bytes()
    generated=('    doc = """Generated from Composed Stage of root layer '+str(path.parent/'initial.usda')+'\n"""\n').encode()
    if raw.count(generated)!=1:raise ValueError('Unexpected generated USD documentation')
    return hashlib.sha256(raw.replace(generated,b'',1)).hexdigest()


def mechanics(spec):
    value=copy.deepcopy(spec);value.pop('source_sample');value['config'].pop('sample')
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    job=args.job.resolve();proof=validate_manifest(job/'native_articulated_qualification.json');source=read(job/'source_sample.json')
    equivalent.validate_target(proof,source,job)
    target=equivalent.controller_spec(proof,source,read(job/'task_config.json'));reference=equivalent.anchor_spec(proof);rows=[]
    if Path(native.__file__).resolve()!=job/'scripts/components_articulated_g1.py':raise ValueError('Unexpected native producer import')
    with tempfile.TemporaryDirectory(prefix='native-drawer-equivalence-') as temporary:
        for label,spec in (('anchor',reference),('target',target)):
            folder=Path(temporary)/label;folder.mkdir();path=folder/'initial.usda'
            stage=native.build_native_scene(path,spec);flat=folder/'flattened.usda';stage.Flatten().Export(str(flat))
            rows.append(dict(role=label,source_sample=spec['source_sample'],scene_sha256=normalized_stage_hash(flat),mechanics=mechanics(spec)))
            del stage
    view=public_spec(target,source['number'])
    checks=dict(scene_equal=rows[0]['scene_sha256']==rows[1]['scene_sha256'],reset_controller_equal=rows[0]['mechanics']==rows[1]['mechanics'],
        original_criteria_equal=equivalent.checker_signature(reference['config'])==equivalent.checker_signature(target['config']),
        public_target_identity=view['number']==view['source_clip_id']==source['number'] and view['source_sample']==source and view['mechanics_template_clip_id']==505)
    result=dict(status='CPU_MECHANICS_EQUAL_NOT_TARGET_SUCCESS' if all(checks.values()) else 'REJECTED_CPU_DIFFERENCE',checks=checks,
        source_sample=source,mechanics_template_clip_id=505,source_clip_id=source['number'],rows=rows,
        producer_sha256={name:sha(job/'scripts'/name) for name in equivalent.CPU_PRODUCERS},
        normalization='Only generated USD root-layer documentation path; no authored scene property removed',model_calls=0,simulator_calls=0,
        target_task_success=None,target_physical_success=None,source_persona_success=None)
    write_new(args.out,result)
    if not all(checks.values()):raise ValueError('Target native mechanics differ from anchor')


if __name__=='__main__':main()
