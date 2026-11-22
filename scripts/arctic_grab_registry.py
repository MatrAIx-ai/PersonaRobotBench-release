"""Exact CPU source contracts for the 17 claimed B06 ARCTIC grab recordings.

Candidate identity is not physical readiness. Every source-specific fixture
still requires fresh positive/no-action/wrong-action controls before inference.
Only first-frame source state is returned; future trajectories, annotations and
expert motor routes are never part of checker_goals(). No SDK/USD imports.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

_ROWS = (
 (406,'s02/box_grab_01','c3f3956fb92513c500eb4827bd972cd9b949e0d42f707c22d13042b59918096f','4a76bbd0c9112e68b7abb4fbd751420fcb54e7952bf17904d3d46ddda038bdbb'),
 (410,'s7/box_grab_01','db9db31316ee247b0c8d3a1ca279f6aeed7a12f4d4d70d1d2f5acf824729dadf','54c56df786e3427587519f3c5b5f8935a56222cd0a300ebfab7fea4919e80c9f'),
 (411,'s04/capsulemachine_grab_01','e6c7473b95cb4f3eff842c5da16b98652ceef0a701160780b1fd425da30b22f9','912be47e9ebb218620a50111778661163980f4e0c1ae62e51a7bd44cdf5cc290'),
 (412,'s05/ketchup_grab_01','5a4ec2593ca4cb110fb44d7ffb6a91ae845b00f7d238d448facff27a7ec4002f','3869642fbf2ca118e6e1f03e2d2586b17577de726713bc0cc7b93ca1e4aae30c'),
 (413,'s07/laptop_grab_01','5b752d0a1f6d0758942a83a7e023f58a32b0cc77f5bae4474e8725df91c686b5','84ea545542ab1f05ecb4aa8049fb7fcd086072a632741ba64c620ad0656e2ef4'),
 (414,'s06/capsulemachine_grab_01','fb4c1439f500db4e531af89070771e289492176a3a434c195c9be27b7c1f42ed','9cb1cfe165f2d4115f0fb35215b366313677887f1e8d218e342ad4a70f53b349'),
 (416,'s10/ketchup_grab_01','9c6d57f57afd831c3e8692a18be600bdc97c3bc526ead765c1e0f07893fc3670','f4f8acb49fa2528a4869bf4361ebd07c3cf085ff928076e886011f81dc2c6615'),
 (418,'s04/laptop_grab_01','b9de812c16967aa12ce7195390b23dc7e27f098efe3c1931a20e59fae86de6c1','5e17c16a379abbe8785ab8fb41b27ae593430b59613e9b56b6d8986567179de3'),
 (421,'s07/ketchup_grab_01','4bdf7e2585cbe5a8484d69d51e13742eda989ac87ce19a1d2da25a94a0c84eaf','013a8f711be9cf3af7747b316743305c94253201f27461df58acd4d15aeb132d'),
 (425,'s05/capsulemachine_grab_01','a64fc245b0c6b550ab4c57d3b604570b4a09558419fde43e0cdc4a4844bc9bdf','39ced131bb3ea6f1d6d3d383bff94f3eb0bff1cce059da57aef5912043169758'),
 (426,'s04/box_grab_01','096a39870e925b9a61e9762f2d6cf0908456cd3fe2c68a3676e1dad9c1c281ef','c9100af5652d604f1011ce99fc891737710faf3086f75973f9da9eb9dc1f89d6'),
 (432,'s05/laptop_grab_01','d51ebd1978c6bf63b584199c67de266cc85a17638efcd13ee6de86956b69a13f','b85fb294067dde29de6e49aaf94ccdf68db9c292a1f1ce5ecb4b9d0f4fddfb92'),
 (433,'s04/ketchup_grab_01','9d054fb2673ea063048604e5f9e8c0a3147b69e5762b10900bca0f3a33bf1a1a','6f50b459468552c9f5de83b28cf382f2af3aa334383845e6cc4ac0c923b2a617'),
 (439,'s02/capsulemachine_grab_01','318466c7bf464e3330607ee875a74cf4b42d7105562b2f0da5ea7a21f891e9c0','29427dc63b7bd5298c97db889396152f2fbd76091b176e92038767e749c6f7db'),
 (440,'s05/box_grab_01','ba4b130394be5f7d42379b927b7987dcfc61d32a7905ebd02126a41b33bf1823','62b3029ddc03761b5996435ff59f1247e1967a731758de0d26e089e0cee54ce4'),
 (447,'s01/laptop_grab_01','b6c9e056909583ab3b34aa21140b3c36154adf0c089f5602baf12cba0fc298bd','0f01d7138b961e87c9ffbff18fac949279f97930f6cb115f7095c6b2f6d8e8f5'),
 (448,'s02/ketchup_grab_01','36e8fcaebcaab3e87975fb88c32583053c736f6f5873add07745dcc3f84c1e32','512925adf9576a6fa6740f95c43dbd99f17e8c59944c00f7f3d19eef190ebca0'),
)
_LEGACY_RECEIPT_IDS = (406,)
if os.environ.get('PRB_ARCTIC_REGISTRY_B05') == '1':  # Default keeps the 17/15 B06 registry.
    import arctic_grab_registry_b05 as _b05
    _ROWS = _ROWS+_b05.ROWS
    _LEGACY_RECEIPT_IDS = _LEGACY_RECEIPT_IDS+_b05.LEGACY_RECEIPT_IDS
if os.environ.get('PRB_ARCTIC_REGISTRY_SOURCE465') == '1':
    # Independently delivered original grab source; full identity fields are
    # present. No legacy exemption or physical-control inheritance is granted.
    _ROWS = _ROWS + ((465, 's01/ketchup_grab_01',
        'f89e554411cc50677460d948809ca2de411d60d4ff97c8a67d325f5935a8bef5',
        '07c1855ee1db68686f060a97cef06e57376d819b9bee5deb98f4b3ec07075188'),)
if os.environ.get('PRB_ARCTIC_REGISTRY_SOURCE456') == '1':
    # Exact independently delivered source. No prior row, physical criterion or
    # legacy receipt exception changes; own native controls remain mandatory.
    _ROWS = _ROWS + ((456, 's01/capsulemachine_grab_01',
        '203e5963f3efb407c7bad9dc98edfc7404810fa01da42c4d57839f1b84154960',
        '83d46aa5ec0093ebd142a6e19b2b6a38f35ffa66ad1a3102d4377ed2c66411d9'),)
if os.environ.get('PRB_ARCTIC_REGISTRY_SOURCE457') == '1':
    # Exact own source only; original criteria and legacy exemptions stay fixed.
    # Fresh native controls are required before any model admission.
    _ROWS = _ROWS + ((457, 's02/laptop_grab_01',
        'dab45fd7e19ea30959449d7e38551981eb99da5678a1a0a072387341e4ac4d4a',
        'c6d648783f0e69c0211b3c2c41009cb061dcf75d57761192c35f194c1d625244'),)
USE_IDS = ()
if os.environ.get('PRB_ARCTIC_USE_B05') == '1':  # Authored subaction clips only; never changes a grab row.
    import arctic_grab_registry_b05 as _b05_use
    _ROWS = _ROWS+_b05_use.USE_ROWS
    _LEGACY_RECEIPT_IDS = _LEGACY_RECEIPT_IDS+_b05_use.USE_LEGACY_RECEIPT_IDS
    USE_IDS = tuple(row[0] for row in _b05_use.USE_ROWS)
SUPPORTED = {n:(sample,sample.split('/')[1].split('_use_' if n in USE_IDS else '_grab_')[0]) for n,sample,_,_ in _ROWS}
SOURCE_SHA256 = {n:source for n,_,source,_ in _ROWS}
CONFIG_SHA256 = {n:config for n,_,_,config in _ROWS}
BLOCKERS = {410:'Exact historical final robot trajectory is missing; s7 must not be aliased to s07 or silently refitted.',
            433:'Released first-frame hinge 2.5791964530944824 rad conflicts with inherited 2.5-rad URDF bound; resolve provenance before physics, never silently clamp or expand.'}
PRIMARY_OBJECT_IDS = ()
if os.environ.get('PRB_ARCTIC_REGISTRY_PRIMARY410') == '1':
    # A separate authored G1 episode may use this exact released object's first
    # state. The missing historical robot partition is not restored or relabeled.
    # The primary-source closure verifier and new own controls remain mandatory.
    SOURCE_SHA256[410] = 'ded644a2488626691488cb91868a9022dd9c67e55948e071c54ebffe971beef7'
    BLOCKERS = {n: reason for n, reason in BLOCKERS.items() if n != 410}
    PRIMARY_OBJECT_IDS = (410,)
CANDIDATES = tuple(n for n in SUPPORTED if n not in BLOCKERS)
OBJECT_URDF_SHA256 = {'box':'2b2f2edbd50130e1531eb9790461f79d877455b7fdd96f66234de03919f7fac4',
 'capsulemachine':'56397463aeb117532efc99b692e978c797b889838a863bd4155d00232ff84c02',
 'ketchup':'f71a1951283d9eb9d0e36c19bdfd6f5c8e2907c5541f0351c5030e638a3e88d5',
 'laptop':'fd30a24f808204be9f662cf865b8dd085777c0599989a0c45998158c3bc5e12c'}
PORTABLE_RIGHT_HAND = 'examples/real_human/assets/urdfs/sharpawave/right_sharpa_wave.urdf'
PORTABLE_RIGHT_SHA256 = '00c0d7752d592560cb2e1f56aac0297fadc2326e59da8819e93978a985f61100'
HISTORICAL_RIGHT_SHA256 = 'c867b251368415ab0f5171318c9e872a280edd68dd2b3d6142f2eec1d19eefab'
NUMERIC_ROUNDOFF_RAD = 1e-6  # Serialization boundary tolerance, not a task criterion; no clamping.
RESOURCE_MOUNTS = {'data','motion_player','manifests','reports','success_check','examples'}


class RegistryError(ValueError):
    pass


class RegistryBlocked(RegistryError):
    pass


def _require(value, message):
    if not value: raise RegistryError(message)


def _number(value):
    return type(value) in (int,float) and math.isfinite(value)


def _path(root, relative):
    """Confine nested paths; allow the launcher's deliberate resource mounts."""
    root=Path(root).absolute();relative=Path(relative)
    _require(not relative.is_absolute() and relative.parts and '..' not in relative.parts,
             'Absolute or traversing repository input path')
    anchor=root/relative.parts[0]
    _require(not anchor.is_symlink() or relative.parts[0] in RESOURCE_MOUNTS,'Unapproved resource mount')
    path=root/relative
    for part in range(2,len(relative.parts)+1):
        _require(not (root/Path(*relative.parts[:part])).is_symlink(),'Nested symlink input is not allowed')
    try:path.resolve().relative_to(anchor.resolve() if anchor.is_dir() else root.resolve())
    except ValueError as exc:raise RegistryError('Input escapes its resource mount') from exc
    return path


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def _record(path, expected=None):
    path=Path(path)
    _require(path.is_file() and not path.is_symlink(),'Missing or aliased input: '+str(path))
    result={'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)}
    _require(expected is None or result['sha256']==expected,'Input SHA256 differs: '+str(path))
    return result


def _read(path):
    _record(path)
    result=json.loads(Path(path).read_text())
    json.dumps(result,allow_nan=False)
    return result


def entry(number):
    _require(type(number) is int and number in SUPPORTED,'Only exact B06 grab IDs are registered')
    sample,family=SUPPORTED[number]
    return {'number':number,'dataset':'arctic','sample_id':sample,'user_id':sample.split('/')[0],
            'key':'arctic/'+sample,'action':('use ' if number in USE_IDS else 'grab ')+family,'object_family':family,
            'source_sha256':SOURCE_SHA256[number],'config_sha256':CONFIG_SHA256[number],
            'candidate':number in CANDIDATES,'blocker':BLOCKERS.get(number),
            'physical_readiness':'NOT_VALIDATED_REQUIRES_SOURCE_SPECIFIC_CONTROLS',
            'source_persona_outcome':'NOT_VALIDATED'}


def _candidate(number):
    result=entry(number)
    if number in BLOCKERS:raise RegistryBlocked(f'Clip {number}: '+BLOCKERS[number])
    return result


def config_relative(number):
    identity=entry(number)
    if number in USE_IDS:return _b05_use.USE_CONFIG_DIR+identity['sample_id']+'.json'
    return 'success_check/configs/task_configs/arctic/'+identity['sample_id']+'.json'


def _use_config(root,number):
    identity=entry(number);path=_path(root,config_relative(number))
    record=_record(path,CONFIG_SHA256[number]);config=_read(path)
    _require(config.get('sample')=={'dataset':'arctic','sample_id':identity['sample_id']} and config.get('number')==number and
             config.get('task_group_id')==identity['object_family']+'_use','Use contract sample/group mismatch')
    return path,record,config


def _config(root,number):
    if number in USE_IDS:return _use_config(root,number)
    identity=entry(number)
    relative=config_relative(number)
    path=_path(root,relative);record=_record(path,CONFIG_SHA256[number]);config=_read(path)
    _require(config.get('sample')=={'dataset':'arctic','sample_id':identity['sample_id']} and
             config.get('task_group_id')==identity['object_family']+'_grab','Checker sample/group mismatch')
    _require(config.get('task_rules',{}).get('require_lift') is False,
             'This authored table-supported scope requires an actual require_lift=false contract')
    _require(set(config.get('target_rules',{}))=={'_unassigned'} and
             isinstance(config.get('time_window_rules'),dict),'Missing original stable-grasp template')
    return path,record,config


def checker_goals(root,number,entity_id=None):
    """Permitted semantic goals only; inspectable even for blocked sources.

    Binding an entity changes only the template key. It neither authenticates
    a sensor mapping nor supplies physical readiness or an expert route.
    """
    _,record,config=_config(root,number)
    if number in USE_IDS:
        import arctic_use_subaction_b05
        return arctic_use_subaction_b05.goals(number,config['sample']['sample_id'],config,record['sha256'])
    rules=copy.deepcopy(config['target_rules'])
    if entity_id is not None:
        _require(isinstance(entity_id,str) and entity_id.strip() and entity_id!='_unassigned',
                 'An explicit nonempty measured entity binding is required')
        rules={entity_id:rules['_unassigned']}
    return {'schema_version':'arctic.grab_checker_goals/1','clip_id':number,
        'sample':copy.deepcopy(config['sample']),'task_group_id':config['task_group_id'],
        'original_config_schema_version':config.get('schema_version'),'config_sha256':record['sha256'],
        'target_rules':rules,'time_window_rules':copy.deepcopy(config['time_window_rules']),
        'task_rules':copy.deepcopy(config['task_rules']),
        'binding':{'status':'UNBOUND_TEMPLATE_REQUIRES_PREPARED_SENSOR_ENTITY' if entity_id is None else 'BOUND_ENTITY_KEY_ONLY',
                   'entity_id':entity_id},
        'scope':'AUTHORED_TABLE_SUPPORTED_NONLIFTING_STABLE_GRASP',
        'numerical_thresholds_changed':False,'source_persona_outcome':'NOT_VALIDATED'}


def _one(root,relative,key,value):
    rows=_read(_path(root,relative)).get('samples')
    _require(isinstance(rows,list),'Missing source samples list')
    matches=[r for r in rows if r.get(key)==value]
    _require(len(matches)==1,'Missing or ambiguous native sample binding: '+relative)
    return matches[0]


def _historical_relative(path, resource):
    _require(isinstance(path,str),'Missing historical source path')
    marker='/'+resource+'/'
    if path.startswith(resource+'/'):relative=path
    else:
        _require(path.count(marker)==1,'Ambiguous historical resource path')
        relative=resource+'/'+path.split(marker,1)[1]
    _require('..' not in Path(relative).parts,'Traversing historical resource path')
    return relative


def source_binding(root,number):
    """Existing driver-compatible identity binding, with pinned source/config."""
    _require(number not in PRIMARY_OBJECT_IDS,
             'Primary source410 needs its explicit raw-object adapter; historical robot replay binding remains unavailable')
    identity=_candidate(number);root=Path(root).absolute();sample=identity['sample_id'];family=identity['object_family']
    row=_one(root,'motion_player/index.json','number',number)
    manifest=_one(root,'manifests/arctic.json','sample_id',sample)
    artifact=_one(root,'reports/internal_data_delivery/arctic_artifacts.json','sample_id',sample)
    _require(type(row.get('number')) is int and all(row.get(k)==identity[k] for k in
        ('number','dataset','sample_id','user_id','key','action')) and
        manifest.get('user_id')==identity['user_id'] and manifest.get('action')==identity['action'],
        'Native index/manifest sample identity mismatch')
    folder=_path(root,artifact.get('replay_directory',''))
    receipt=folder/'replay_evidence.json';evidence=_read(receipt)
    expected={'sample_id':sample,'user_id':identity['user_id'],'source_dataset':'arctic','semantic_action':identity['action']}
    _require(all(k not in evidence or evidence[k]==v for k,v in expected.items()) and
        (number in _LEGACY_RECEIPT_IDS or all(evidence.get(k)==v for k,v in expected.items())) and
        evidence.get('object_name')==family,'Native receipt sample/object identity mismatch')
    sources=evidence.get('source_files');_require(isinstance(sources,list) and len(sources)==1,'Expected one exact native source')
    source=sources[0];relative=_historical_relative(source.get('path'),'data/v2d')
    sequence='/sequence_id=dataset_'+sample.replace('/','_')+'/robot_name=sharpa_wave/'
    _require(source.get('sha256')==SOURCE_SHA256[number] and sequence in '/'+relative,
             'Native receipt sequence/hash identity mismatch')
    source_record=_record(_path(root,relative),SOURCE_SHA256[number])
    config_path,config_record,_=_config(root,number)
    inventory_relative='reports/internal_data_delivery/arctic_files.json'
    by_path={}
    for inventory_path in ['reports/internal_data_delivery/arctic_artifacts.json',inventory_relative]:
        inventory=_read(_path(root,inventory_path)).get('files')
        _require(isinstance(inventory,list),'Missing native asset file inventory')
        seen=set()
        for item in inventory:
            p=item.get('path');_require(isinstance(p,str) and p not in seen,'Ambiguous native file inventory')
            _require(not Path(p).is_absolute() and '..' not in Path(p).parts and
                     isinstance(item.get('sha256'),str) and len(item['sha256'])==64 and
                     all(c in '0123456789abcdef' for c in item['sha256']) and
                     type(item.get('bytes')) is int and item['bytes']>=0,'Malformed native file inventory binding')
            seen.add(p)
            if p in by_path:
                _require(all(by_path[p].get(k)==item.get(k) for k in ('sha256','bytes')),'Conflicting native file inventory')
            by_path[p]=item
    def checked(path):
        relative=str(path.relative_to(root));item=by_path.get(relative)
        _require(item is not None,'Native file lacks an independent delivery hash: '+relative)
        r=_record(path,item.get('sha256'));_require(r['bytes']==item.get('bytes'),'Native file byte-length mismatch')
        return r
    checked(receipt)
    assets={}
    for role,relative_asset in [('left','left/left_sharpa_wave/left_sharpa_wave.usda'),
        ('right','right/right_sharpa_wave/right_sharpa_wave.usda'),('object','object/'+family+'/'+family+'.usda')]:
        path=_path(root,str((folder/'converted_assets'/relative_asset).relative_to(root)))
        declared=_historical_relative(evidence.get('converted_assets',{}).get(role),'data/isaac')
        _require(declared==str(path.relative_to(root)),'Native converted asset belongs to another source')
        assets[role]=checked(path)
    converted=folder/'converted_assets'
    prefix=str(converted.relative_to(root))+'/'
    expected_assets={p for p in by_path if p.startswith(prefix)}
    actual_assets={str(p.relative_to(root)) for p in converted.rglob('*') if p.is_file() or p.is_symlink()}
    _require(expected_assets and actual_assets==expected_assets,'Incomplete or unlisted native asset dependencies')
    asset_files=[checked(_path(root,p)) for p in sorted(expected_assets)]
    _require(asset_files,'Native asset dependencies are missing')
    urdf_relative='data/v2d/arctic_authorized_pilot/human_motion_data/arctic/object_assets/urdfs/arctic/'+family+'.urdf'
    urdf_path=_path(root,urdf_relative);urdf_record=_record(urdf_path,OBJECT_URDF_SHA256[family])
    _require(evidence.get('urdfs',{}).get('object',{}).get('sha256')==urdf_record['sha256'] and
        evidence.get('urdfs',{}).get('right',{}).get('sha256')==HISTORICAL_RIGHT_SHA256,
        'Historical object/hand URDF identity mismatch')
    binding={'sample_id':sample,'object_family':family,'native_receipt_file':str(receipt.relative_to(root)),
        'native_receipt_sha256':sha(receipt),'source_file':relative,'source_sha256':source_record['sha256'],
        'config':str(config_path),'config_sha256':config_record['sha256'],'assets':assets,
        'asset_files':asset_files,'object_urdf':urdf_record,
        'legacy_receipt_identity_fields_missing':number in _LEGACY_RECEIPT_IDS and not all(k in evidence for k in expected),
        'identity_files':[{'path':p,'sha256':sha(_path(root,p))} for p in
            ['motion_player/index.json','manifests/arctic.json','reports/internal_data_delivery/arctic_artifacts.json',inventory_relative]],
        'readiness':'NOT_VALIDATED_REQUIRES_SOURCE_SPECIFIC_PHYSICAL_CONTROLS'}
    return folder,copy.deepcopy(row),evidence,binding


def _hand_limits(root,hand_urdf):
    path=_path(root,PORTABLE_RIGHT_HAND) if hand_urdf is None else Path(hand_urdf).absolute()
    record=_record(path)
    _require(record['sha256'] in {PORTABLE_RIGHT_SHA256,HISTORICAL_RIGHT_SHA256},'Unrecognized right-hand URDF bytes')
    limits={}
    for joint in ET.parse(path).getroot().findall('joint'):
        if joint.get('type')=='fixed':continue
        _require(joint.get('type')=='revolute' and joint.find('limit') is not None,'Unbounded/unsupported hand joint')
        name=joint.get('name');bound=joint.find('limit')
        _require(name and name.startswith('right_') and name not in limits,'Missing/duplicate right-hand joint identity')
        lo,hi=float(bound.get('lower')),float(bound.get('upper'))
        _require(_number(lo) and _number(hi) and lo<=0<=hi,'Invalid hand bounds/neutral opening')
        limits[name]=[lo,hi]
    _require(len(limits)==22,'Incomplete original right-hand joint coverage')
    return limits,record


def _read_sequence(path):
    import pyarrow.parquet as pq  # Pure CPU, imported only by numerical resolution.
    columns=['object_name','fps','right_robot_finger_joint_names','robot_right_wrist_position',
        'robot_right_wrist_wxyz','robot_right_finger_joints','object_root_position','object_root_axis_angle','object_articulation']
    table=pq.ParquetFile(path).read(columns=columns,use_threads=False)
    rows=table.to_pylist()
    _require(len(rows)==1,'Expected one exact source sequence/robot partition')
    return rows[0]


def resolve_grab(root,number,hand_urdf=None):
    folder,row,evidence,binding=source_binding(root,number)
    hand_limits,hand_record=_hand_limits(root,hand_urdf)
    path=_path(root,binding['source_file']);data=_read_sequence(path)
    _require(data.get('object_name')==SUPPORTED[number][1] and _number(data.get('fps')) and data['fps']>0,
             'Numerical source object/fps mismatch')
    trajectories=['robot_right_wrist_position','robot_right_wrist_wxyz','robot_right_finger_joints',
                  'object_root_position','object_root_axis_angle','object_articulation']
    frames=len(data.get('object_articulation',[]))
    _require(frames>0 and frames==evidence.get('source_frames') and
             all(isinstance(data.get(k),list) and len(data[k])==frames for k in trajectories),
             'Missing or inconsistent source first-frame arrays')
    def vector(key,size):
        value=data[key][0]
        _require(isinstance(value,list) and len(value)==size and all(_number(v) for v in value),
                 'Nonfinite or malformed source first state: '+key)
        return value
    names=data.get('right_robot_finger_joint_names');values=vector('robot_right_finger_joints',22)
    _require(isinstance(names,list) and len(names)==22 and len(set(names))==22 and set(names)==set(hand_limits),
             'Source hand-joint names/coverage mismatch')
    joints=dict(zip(names,values))
    for name,value in joints.items():
        lo,hi=hand_limits[name]
        _require(lo-NUMERIC_ROUNDOFF_RAD<=value<=hi+NUMERIC_ROUNDOFF_RAD,'Source hand joint exceeds unchanged bounds: '+name)
    q=vector('robot_right_wrist_wxyz',4)
    _require(abs(math.sqrt(sum(v*v for v in q))-1)<.001,'Source hand quaternion is not normalized')
    urdf=ET.parse(binding['object_urdf']['path']).getroot();joints_xml=[j for j in urdf.findall('joint') if j.get('type')!='fixed']
    _require(len(joints_xml)==1 and joints_xml[0].get('name')=='rotation' and joints_xml[0].get('type')=='revolute',
             'Unexpected source object articulation')
    limit=joints_xml[0].find('limit');_require(limit is not None,'Missing object hinge bounds')
    lo,hi=float(limit.get('lower')),float(limit.get('upper'));angle=data['object_articulation'][0]
    _require(_number(lo) and _number(hi) and lo<=hi and _number(angle) and
             lo-NUMERIC_ROUNDOFF_RAD<=angle<=hi+NUMERIC_ROUNDOFF_RAD,'Source hinge conflicts with unchanged object bounds')
    state={'hand_position':vector('robot_right_wrist_position',3),'hand_quaternion_wxyz':q,'hand_joints':joints,
        'object_position':vector('object_root_position',3),'object_axis_angle':vector('object_root_axis_angle',3),
        'object_joint_rad':angle,'source_sample':row,'source_file':binding['source_file'],
        'source_sha256':binding['source_sha256'],'native_binding':binding}
    return {'number':number,'identity':entry(number),'folder':str(folder),'state':state,
        'hand_joint_limits_rad':hand_limits,'hand_urdf':hand_record,
        'object_joint_limits_rad':[lo,hi],'config':binding['config'],'config_sha256':binding['config_sha256'],
        'checker_goals':checker_goals(root,number),'assets':binding['assets'],'source_frames':frames,
        'numeric_serialization_tolerance_rad':NUMERIC_ROUNDOFF_RAD,'source_values_clamped':False,
        'physical_readiness':'NOT_VALIDATED_REQUIRES_SOURCE_SPECIFIC_PHYSICAL_CONTROLS',
        'source_persona_outcome':'NOT_VALIDATED'}


def first_state(root,number,hand_urdf=None):
    resolved=resolve_grab(root,number,hand_urdf)
    return Path(resolved['folder']),resolved['state']
