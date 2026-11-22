"""Local metadata paths only; preserve binary scene and archived motion bytes."""
import argparse,hashlib,json
from pathlib import Path
from pxr import Usd
p=argparse.ArgumentParser();p.add_argument('--policy',type=Path,required=True);p.add_argument('--case',type=Path,required=True);a=p.parse_args()
file=a.policy/'policy_scene.json';raw=file.read_bytes();meta=json.loads(raw);case=json.loads(a.case.read_text());source=Path(case['motion_path']);assert hashlib.sha256(source.read_bytes()).hexdigest()==meta['source_sha256']
backup=a.policy/'policy_scene.cs01.json'
if not backup.exists():backup.write_bytes(raw)
meta['cs01_source_case_sha256']=meta['source_case_sha256'];meta['source_case_sha256']=hashlib.sha256(a.case.read_bytes()).hexdigest();meta['source_motion_path']=str(source);meta['source_scene_path']=str(a.case.parent/'source_scene.usda')
meta['localization_scope']='Metadata paths only; initial.usdc and original source archive unchanged'
file.write_text(json.dumps(meta,indent=2)+'\n');stage=Usd.Stage.Open(str(a.policy/meta['scene']));assert stage and not stage.GetCompositionErrors()
print('LOCAL_METADATA_SOURCE_HASH_AND_SCENE_COMPOSITION_PASS',flush=True)
