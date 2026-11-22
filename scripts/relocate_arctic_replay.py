#!/usr/bin/env python3
"""Relocate an archived ARCTIC scene snapshot without editing its evidence.

The original captures use absolute actor-asset paths from another computer.
Only references bound to the same sample's inventoried converted assets may be
replaced. Composed meshes and every dependency are checked with real OpenUSD.
This makes the saved scene loadable; it does not regenerate motion, execute a
policy, enable dynamics, or establish task/persona success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def confined_file(root, relative):
    p = PurePosixPath(relative)
    if p.is_absolute() or not p.parts or any(x in ('..', '.') for x in p.parts):
        raise ValueError('Unsafe relative asset path')
    current = root
    for part in p.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError('Symlink assets are not an immutable local binding')
    current.resolve().relative_to(root)
    if not current.is_file():
        raise ValueError('Missing local asset: ' + relative)
    return current


def bindings(root, number):
    if number not in range(404, 454):
        raise ValueError('Only claimed B06 IDs 404–453 are supported')
    index = read(root / 'motion_player/index.json')
    matches = [r for r in index['samples'] if r['number'] == number]
    if len(matches) != 1 or matches[0]['dataset'] != 'arctic':
        raise ValueError('Ambiguous or non-ARCTIC clip identity')
    row = matches[0]
    if row['sample_id'].split('/')[0] != row['user_id']:
        raise ValueError('Source participant mismatch')
    inventory = read(root / 'reports/internal_data_delivery/arctic_artifacts.json')
    found = [r for r in inventory['samples'] if r['sample_id'] == row['sample_id']]
    if len(found) != 1:
        raise ValueError('No unique historical sample binding')
    record = found[0]
    expected = {}
    for f in inventory['files']:
        if f['path'] in expected:
            raise ValueError('Duplicate inventoried asset path')
        expected[f['path']] = f
    scene_rel = record['replay_directory'] + '/replay_scene.usda'
    scene = confined_file(root, scene_rel)

    def verify(path):
        relative = path.relative_to(root).as_posix()
        if relative not in expected:
            raise ValueError('Asset absent from immutable inventory: ' + relative)
        entry = expected[relative]
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError('Archived asset hash mismatch: ' + relative)
        return entry

    verify(scene)
    return row, record, scene, verify


def relocate(root, number, out):
    # Import lazily so path and identity checks also have lightweight unit tests.
    from pxr import Sdf, Usd, UsdGeom, UsdUtils

    root = Path(root).resolve()
    row, record, scene, verify = bindings(root, number)
    out = Path(out).absolute()
    out.resolve().relative_to(root / 'outputs')
    # Reject pre-existing destinations and symlinked parent paths.
    current = out
    while current != root:
        if current.is_symlink():
            raise ValueError('Output parent must not be a symlink')
        current = current.parent
    if out.exists():
        raise ValueError('Use a fresh output directory; prior attempts are retained')
    original = Sdf.Layer.FindOrOpen(str(scene))
    if original is None:
        raise ValueError('Archived scene layer did not open')
    layer = Sdf.Layer.CreateAnonymous('portable_arctic.usda')
    layer.TransferContent(original)
    changes = []

    def remap(asset):
        marker = '/converted_assets/'
        if marker not in asset:
            raise ValueError('Unknown external asset; refuse guessed relocation: ' + asset)
        suffix = asset.split(marker, 1)[1]
        relative = record['replay_directory'] + marker + suffix
        target = confined_file(root, relative)
        entry = verify(target)
        replacement = os.path.relpath(target, out).replace(os.sep, '/')
        changes.append({'original': asset, 'replacement': replacement,
                        'asset': relative, 'sha256': entry['sha256']})
        return replacement

    UsdUtils.ModifyAssetPaths(layer, remap)
    if len(changes) != 3 or len({c['asset'] for c in changes}) != 3:
        raise ValueError('Expected exactly the left hand, right hand and object references')
    if {c['asset'].split('/converted_assets/', 1)[1].split('/')[0] for c in changes} != {'left', 'right', 'object'}:
        raise ValueError('Actor reference roles do not match the archived sample')
    # Verify all remaining layer content is identical after undoing only paths.
    restored = Sdf.Layer.CreateAnonymous('restored_arctic.usda')
    restored.TransferContent(layer)
    inverse = {c['replacement']: c['original'] for c in changes}
    UsdUtils.ModifyAssetPaths(restored, lambda asset: inverse[asset])
    if restored.ExportToString() != original.ExportToString():
        raise ValueError('Relocation changed more than actor asset references')
    out.mkdir(parents=True)
    destination = out / 'replay_scene.usda'
    layer.Export(str(destination))
    stage = Usd.Stage.Open(str(destination))
    if stage is None or stage.GetCompositionErrors():
        raise ValueError('Relocated scene has USD composition errors; failed output retained')
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(destination))
    if unresolved:
        raise ValueError('Unresolved scene dependencies: ' + ', '.join(map(str, unresolved)))
    counts = {}
    for name in ('left', 'right', 'object'):
        prim = stage.GetPrimAtPath('/World/' + name)
        counts[name] = sum(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())) if prim else 0
    if not all(counts.values()):
        raise ValueError('At least one actor has no composed mesh geometry')
    # Dependencies must be either the new scene or original inventoried files.
    dependencies = []
    for source in [Path(l.realPath) for l in layers if l.realPath] + [Path(a) for a in assets]:
        source = source.resolve()
        if source == destination.resolve():
            continue
        entry = verify(confined_file(root, source.relative_to(root).as_posix()))
        dependencies.append({'path': source.relative_to(root).as_posix(), 'sha256': entry['sha256']})
    verify(scene)
    report = {
        'schema': 'prb.arctic-scene-relocation/1', 'status': 'PASS_SCENE_COMPOSITION_ONLY',
        'number': number, 'sample_id': row['sample_id'], 'user_id': row['user_id'],
        'semantic_action': row['action'], 'original_scene': scene.relative_to(root).as_posix(),
        'original_scene_sha256': digest(scene), 'scene': str(destination),
        'scene_sha256': digest(destination), 'replacements': changes,
        'dependencies': sorted(dependencies, key=lambda r: r['path']),
        'unresolved_dependencies': [], 'composed_mesh_counts': counts,
        'only_actor_references_changed': True, 'originals_unchanged': True,
        'historical_reported_status': record['reported_status'],
        'physics_validated': False, 'task_success': 'NOT_RUN',
        'designed_persona_success': 'N/A', 'source_persona_success': 'NOT_VALIDATED',
        'astra_model_calls': 0, 'full_motion_reexecution': False,
        'scope': 'Loadable archived kinematic scene snapshot; not a motor-driven interaction or autonomous rollout.'
    }
    (out / 'relocation.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--number', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = relocate(args.root, args.number, args.out)
    print(json.dumps({k: report[k] for k in ('number', 'status', 'composed_mesh_counts', 'astra_model_calls')}))


if __name__ == '__main__':
    main()
