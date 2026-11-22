"""Rebuild two frozen authored peeler scenes on CPU; never infer target success."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile


def normalized_stage_hash(path):
    path = Path(path)
    raw = path.read_bytes()
    doc = ('    doc = """Generated from Composed Stage of root layer '
           + str(path.parent / 'initial.usda') + '\n"""\n').encode()
    if raw.count(doc) != 1:
        raise ValueError('Unexpected USD generated documentation; do not normalize other scene data')
    return hashlib.sha256(raw.replace(doc, b'', 1)).hexdigest()


def validate_rows(rows, anchor_clip):
    if len(rows) != 2 or rows[0]['clip_id'] != anchor_clip:
        raise ValueError('Unexpected native food comparison anchor')
    keys = ('scene_hash', 'mechanics', 'geometry', 'path')
    if anchor_clip == 123:
        keys += ('original_criteria', 'strict_response_parameters', 'measured_goal_termination')
        if rows[0]['strict_response_parameters'] is not True or rows[0]['measured_goal_termination'] is not True:
            raise ValueError('Potato action/termination contract differs')
    for key in keys:
        if rows[0][key] != rows[1][key]:
            raise ValueError('Target scene/reset/controller differs from qualified anchor: ' + key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--clip', type=int, required=True)
    parser.add_argument('--anchor-clip', type=int, choices=(121, 123), default=121)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    job = args.job.resolve()
    sys.path.insert(0, str(job / 'scripts'))
    import components_food as food
    import components_food_g1 as native
    from pxr import Usd
    for module in (food, native):
        if Path(module.__file__).resolve().parent != job / 'scripts':
            raise ValueError('Scene probe imported an unexpected producer')
    rows = []
    allowed = {121: (126, 131, 161, 171, 181), 123: (128, 133, 168, 173, 183)}
    if args.clip not in allowed[args.anchor_clip]:
        raise ValueError('Target is outside the reviewed native food comparison family')
    with tempfile.TemporaryDirectory(prefix='food-scene-equivalence-') as temporary:
        for clip in (args.anchor_clip, args.clip):
            folder = Path(temporary) / str(clip)
            folder.mkdir()
            stage = Usd.Stage.CreateNew(str(folder / 'initial.usda'))
            spec, _ = native.build_scene(stage, clip, folder,
                mount_offset_vector_m=[0., .3, 0.], clear_workholding=True,
                retract_clearance_m=.04, peel_radial_offset_m=.0015,
                velocity_feedforward=True, solver_iterations=[128, 8])
            rows.append(dict(clip_id=clip, source=spec['source_sample'],
                scene_hash=normalized_stage_hash(folder / 'initial_flattened.usda'),
                mechanics={k: v for k, v in spec.items() if k not in ('source_sample', 'number')},
                geometry=food.peel_geometry(clip), path=food.peel_path(clip),
                strict_response_parameters=clip in food.STRICT_MOUNTED_CLIPS))
            if args.anchor_clip == 123:
                config = json.loads((job/'success_check/configs/task_configs/actionsense'/
                    (spec['source_sample']['sample_id']+'.json')).read_text())
                if config['sample'] != {k: spec['source_sample'][k] for k in ('dataset', 'sample_id')}:
                    raise ValueError('Target criterion source differs')
                rows[-1].update(original_criteria={k: v for k, v in config.items() if k != 'sample'},
                                measured_goal_termination=clip in food.TERMINAL_CLIPS)
            del stage
    validate_rows(rows, args.anchor_clip)
    result = dict(schema='native_food_source_mechanical_equivalence.v1',
        status='CPU_MECHANICS_EQUAL_NOT_TARGET_SUCCESS', anchor_clip_id=args.anchor_clip,
        clip_id=args.clip, source=rows[1]['source'], rows=rows,
        new_model_calls=0, new_physics_trials=0,
        normalization='Only the USD-generated root-layer documentation path; no scene property removed',
        target_task_success=None, target_physical_success=None, source_persona_success=None)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
