"""Audit fresh shared-scene executions, without modifying success thresholds."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from interaction_scoring import score
from object_state_conditions import augment, configure


def read(path):
    return json.loads(path.read_text())


def verify(root):
    rows = []
    specs = [read(root/f'motion_player/interaction/{n}_board_shared_v5/scene.json') for n in (177, 197)]
    scenes = [root/f'motion_player/interaction/{n}_board_shared_v5' for n in (177, 197)]
    assert (scenes[0]/'initial.usda').read_bytes() == (scenes[1]/'initial.usda').read_bytes()
    for key in ['objects', 'supports', 'regions', 'goals', 'initial_joint_positions_rad', 'robot_base_orientation']:
        assert specs[0][key] == specs[1][key], key
    for n, spec, scene in zip((177, 197), specs, scenes):
        tag = f'{n}_board_shared_v5'
        out = root/'outputs/contact_transfer'/tag
        negative = tag+'_no_action'
        subprocess.run([sys.executable, str(root/'scripts/audit_contact_transfer.py'), '--tag', tag, '--baseline-tag', negative], check=True, stdout=subprocess.DEVNULL)
        audit = read(out/'contact_audit.json')
        old = root/f'motion_player/interaction/{n}_fixture'
        assert spec['config'] == read(old/'scene.json')['config']
        for name in ['motion.npz', 'criteria.json', 'bound_config.json']:
            assert (scene/name).read_bytes() == (old/name).read_bytes(), name
        outcomes = []
        review = None
        for current_tag in (tag, negative):
            folder = out.parent/current_tag
            record = read(folder/'verification.json')
            assert record['scene_sha256'] == hashlib.sha256((scene/'initial.usda').read_bytes()).hexdigest()
            for name, digest in record['implementation_sha256'].items():
                source = root/'scripts'/name
                assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
            trace = read(folder/'trace.json')
            frames = read(folder/'measurements.json')
            frames, initial = augment(spec, frames, trace, frames[0])
            config = configure(spec, spec['config'])
            result = score(spec, config, initial, frames)[0]
            outcomes.append(result['outcome'])
            if current_tag == tag:
                counterfactuals = {}
                tail = frames[-max(2, int(config['time_window_rules']['hold_s']*300)):]
                for label, field, value in [('wrong_destination', 'boundary_violation_m', 1.), ('no_target_support', 'support_force_N', 0.), ('not_released', 'hand_force_N', 10.), ('object_still_moving', 'speed_m_s', 1.), ('object_still_rotating', 'angular_speed_rad_s', 2.)]:
                    bad = copy.deepcopy(tail)
                    for f in bad:
                        for obj in f['measurements']['object_states']['value'].values():
                            obj[field] = value
                    counterfactuals[label] = score(spec, config, initial, bad)[0]['outcome']
                bad = copy.deepcopy(tail)
                for f in bad:
                    f['measurements'].pop('object_states')
                counterfactuals['missing_object_measurement'] = score(spec, config, initial, bad)[0]['outcome']
                before = json.dumps([f['measurements']['object_states'] for f in frames], sort_keys=True)
                augment(spec, frames, [{'t': f['t'], 'objects': f['objects']} for f in trace], initial)
                invariant = before == json.dumps([f['measurements']['object_states'] for f in frames], sort_keys=True)
                review = dict(number=n, scene=scene.relative_to(root).as_posix(), kind='transfer', tag=tag,
                              output_root='outputs/contact_transfer', scene_sha256=record['scene_sha256'],
                              legacy_recorded_outcome=record['task_outcome'], outcome=result['outcome'],
                              checks=result['checks'], reason=result.get('reason'),
                              legacy_rescored_outcome=result.get('legacy_upstream_outcome'),
                              object_state_rules=config['task_rules']['object_state'],
                              counterfactual_scorer_tests=counterfactuals,
                              counterfactuals_reject=all(v != 'PASS' for v in counterfactuals.values()),
                              robot_joint_removal_invariance=invariant)
                assert review['counterfactuals_reject'] and invariant
                (folder/'object_state_review.json').write_text(json.dumps(review, indent=2)+'\n')
            frozen = folder/'tested_scripts'
            frozen.mkdir(exist_ok=True)
            for source in (root/'scripts').glob('*.py'):
                if source.name in record['implementation_sha256'] or source.name in ['object_state_conditions.py', 'residue_projection.py', 'verify_board_pair.py', 'unify_board_pair.py', 'audit_contact_transfer.py']:
                    shutil.copyfile(source, frozen/source.name)
            shutil.copyfile(scene/'scene.json', folder/'scene_tested.json')
        row = dict(number=n, positive_object_state=outcomes[0], negative_object_state=outcomes[1],
                   paired_contact_validation=bool(audit.get('paired_validation_pass')),
                   criteria_and_source_motion_unchanged=True,
                   item_order=spec['shared_initial_state']['item_order'], audit=audit, object_state_review=review)
        row['passed'] = outcomes == ['PASS', 'FAIL'] and row['paired_contact_validation']
        rows.append(row)
    result = dict(schema_version=1, compute_host=platform.node(), initial_usd_byte_identical=True,
                  scene_sha256=specs[0]['scene_sha256'], initial_joint_positions_identical=True,
                  object_orientations_identical=True, thresholds_unchanged=True,
                  scope='Fresh PhysX scripted contact demonstrations in a shared initial scene; not source-motion or persona-policy success',
                  passed_count=sum(r['passed'] for r in rows), rows=rows)
    output = root/'outputs/board_shared_v5_verification.json'
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    verify(parser.parse_args().root.resolve())
