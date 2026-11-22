#!/usr/bin/env python3
"""Convert one hash-bound prepared humanoid model; no motion or physics trial."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset-report',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();prepared=json.loads(a.asset_report.read_text());assets=prepared['assets']
    model=Path(assets['prepared_mjcf']).resolve(strict=True)
    inputs=[(model,assets['prepared_mjcf_sha256'])]
    inputs += [(Path(x['file']).resolve(strict=True),x['sha256']) for x in assets['meshes']]
    for file,digest in inputs:
        if sha(file)!=digest:raise ValueError(f'Prepared asset hash mismatch: {file}')
    output=a.output.resolve();output.mkdir(parents=True,exist_ok=False)
    report={'status':'RUNNING','prepared_asset_report':{'path':str(a.asset_report.resolve()),'sha256':sha(a.asset_report)},
            'source_mjcf':{'path':str(model),'sha256':sha(model)},'motion_replayed':False,
            'physics_evaluated':False,'source_assets_modified':False}
    app=None;start=time.monotonic()
    try:
        from isaacsim import SimulationApp
        app=SimulationApp({'headless':True,'multi_gpu':False})
        import omni.kit.app
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate('isaacsim.asset.importer.mjcf',True)
        from isaacsim.asset.importer.mjcf import MJCFImporter,MJCFImporterConfig
        from pxr import Usd,UsdPhysics
        cfg=MJCFImporterConfig(mjcf_path=str(model),usd_path=str(output/'converted_assets'),
            import_scene=False,merge_mesh=False,fix_base=False,joint_target_type='none',
            collision_from_visuals=False,allow_self_collision=False)
        converted=Path(str(MJCFImporter(cfg).import_mjcf())).resolve(strict=True)
        stage=Usd.Stage.Open(str(converted));root=stage.GetDefaultPrim()
        if not root:raise ValueError('Converted model has no default prim')
        variants=root.GetVariantSet('Physics')
        if variants.GetVariantNames():
            choice=next((x for x in ('physx','physics') if x in variants.GetVariantNames()),None)
            if choice is None:raise ValueError('Converted model has no supported physics variant')
            variants.SetVariantSelection(choice)
        links=[str(x.GetPath()) for x in stage.Traverse() if x.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(links)!=28:raise ValueError(f'Expected prepared handless H1_2 28 physical links, found {len(links)}')
        for file,digest in inputs:
            if sha(file)!=digest:raise ValueError('Source asset changed during conversion')
        report.update(status='PASS_ASSET_CONVERSION_ONLY',converted_usd=str(converted),converted_usd_sha256=sha(converted),
            physical_link_paths=links,source_assets_unchanged=True,
            generated_files=[{'path':str(x),'sha256':sha(x),'bytes':x.stat().st_size} for x in output.rglob('*') if x.is_file()],
            limitations=['Asset conversion and physical link presence only, not simulation/control success.',
                         'No floor, source room, motion or physical interaction was created.'])
    except Exception as exc:
        report.update(status='FAIL',error=str(exc),traceback=traceback.format_exc());raise
    finally:
        report['wall_seconds_before_app_shutdown']=time.monotonic()-start
        (output/'conversion_evidence.json').write_text(json.dumps(report,indent=2)+'\n')
        if app:app.close()
    print(report['status'])

if __name__=='__main__':main()
