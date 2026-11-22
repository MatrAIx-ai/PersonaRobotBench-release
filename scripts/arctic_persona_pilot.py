#!/usr/bin/env python3
"""One CPU-only, source-history geometric proxy; never an original persona rule.

Calibrate before reading the robot trajectory.  Independent s04 grab histories
define an empirical envelope of median bilateral wrist/object-centroid balance.
No query motion, demographics, task outcome, force or model target defines it.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
STAGING = Path('/home/haichao/code/persona_pilot_staging')
QUERY = 's04/capsulemachine_grab_01'
SUPPORTS = ('s04/box_grab_01', 's04/laptop_grab_01', 's04/ketchup_grab_01')
SCHEMA = 'arctic.source_history_geometry_pilot/1'
MANO_SHA = {'left': 'c4022f7083f2ca7c78b2b3d595abbab52debd32b09d372b16923a801f0ea6a30',
            'right': '45d60aa3b27ef9107a7afd4e00808f307fd91111e1cfa35afd5c4a62de264767'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def artifact(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}


def require(condition, message):
    if not condition: raise ValueError(message)


def verify(row):
    p = Path(row['path'])
    require(p.is_file() and sha(p) == row['sha256'], 'Historical hash mismatch: ' + str(p))
    return p


def write(path, value):
    with Path(path).open('x') as f: json.dump(value, f, indent=2, allow_nan=False); f.write('\n')


def vectors(value, label):
    a = np.asarray(value, dtype=float)
    require(a.ndim == 2 and a.shape[1] == 3 and len(a) > 1 and np.isfinite(a).all(), label + ': finite [N,3] required')
    return a


def balance(left, right, center):
    left, right, center = [vectors(a, k) for a, k in [(left, 'left'), (right, 'right'), (center, 'center')]]
    require(left.shape == right.shape == center.shape, 'Frame alignment differs')
    dl, dr = np.linalg.norm(left-center, axis=1), np.linalg.norm(right-center, axis=1)
    require(np.all(dl + dr > 1e-9), 'Undefined bilateral distance denominator')
    return dl/(dl+dr), dl, dr


def classify(value, bounds):
    require(np.isfinite(value) and len(bounds) == 2 and np.isfinite(bounds).all(), 'Nonfinite criterion')
    require(0 <= bounds[0] <= bounds[1] <= 1, 'Invalid frozen envelope')
    return bool(bounds[0] <= value <= bounds[1])


def surface_summary(vertices, faces):
    v = vectors(vertices, 'mesh vertices'); f = np.asarray(faces, dtype=int)
    require(f.ndim == 2 and f.shape[1] == 3 and f.min() >= 0 and f.max() < len(v), 'Triangular mesh required')
    triangles = v[f]
    area = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]), axis=1)/2
    require(np.isfinite(area).all() and area.sum() > 0, 'Invalid mesh area')
    return {'area_m2': float(area.sum()), 'centroid_m': np.average(triangles.mean(axis=1), axis=0, weights=area).tolist(),
            'triangles': len(f), 'bounds_m': [v.min(axis=0).tolist(), v.max(axis=0).tolist()]}


def source_geometry(record, inputs):
    import trimesh
    urdf = STAGING / record['files']['object_urdf']
    inputs[str(urdf)] = artifact(urdf)
    catalog = json.loads((REPO/'manifests/arctic.json').read_text())['samples']
    released = {x['local_path']: x['sha256'] for r in catalog for x in r['provenance']['source_files']}
    require(sha(urdf) == released[str(urdf.relative_to(STAGING))], 'Released object URDF changed')
    tree = ET.parse(urdf).getroot(); result = {}
    for part in ('bottom', 'top'):
        visual = tree.find(f"link[@name='{part}']/visual")
        origin = visual.find('origin'); mesh = visual.find('geometry/mesh')
        require(origin is not None and origin.attrib.get('xyz') == '0 0 0' and origin.attrib.get('rpy') == '0 0 0', 'Unexpected source visual transform')
        require(mesh.attrib.get('scale') == '1 1 1', 'Unaccounted source mesh scale')
        path = urdf.parent / mesh.attrib['filename']; inputs[str(path)] = artifact(path)
        require(sha(path) == released[str(path.relative_to(STAGING))], 'Released visual mesh changed')
        loaded = trimesh.load(path, force='mesh', process=False)
        result[part] = surface_summary(loaded.vertices, loaded.faces)
    joint = tree.find("joint[@name='rotation']")
    require(joint.find('origin').attrib.get('xyz') == '0 0 0' and joint.find('origin').attrib.get('rpy', '0 0 0') == '0 0 0', 'Unsupported source articulation frame')
    result['axis'] = list(map(float, joint.find('axis').attrib['xyz'].split()))
    return result


def source_centers(obj, geom):
    require(obj.ndim == 2 and obj.shape[1] == 7 and np.isfinite(obj).all(), 'Invalid original object trajectory')
    b, t = geom['bottom'], geom['top']; area = b['area_m2'] + t['area_m2']
    top = Rotation.from_rotvec(obj[:,0,None]*np.asarray(geom['axis'])).apply(np.tile(t['centroid_m'], (len(obj),1)))
    local = (b['area_m2']*np.asarray(b['centroid_m']) + t['area_m2']*top)/area
    return Rotation.from_rotvec(obj[:,1:4]).apply(local) + obj[:,4:7]/1000


def calibrate(out):
    import smplx
    import torch
    torch.set_num_threads(1)
    manifest = REPO/'manifests/arctic.json'
    records = {x['sample_id']: x for x in json.loads(manifest.read_text())['samples']}
    inputs = {str(manifest): artifact(manifest), str(Path(__file__).resolve()): artifact(__file__)}
    model_dir = STAGING/'data/raw/licensed_models/mano_v1_2/models'
    models = {}
    for side in ('left', 'right'):
        p = model_dir/f'MANO_{side.upper()}.pkl'; inputs[str(p)] = artifact(p)
        require(sha(p) == MANO_SHA[side], 'Licensed MANO model differs from existing acquisition')
        models[side] = smplx.MANO(str(model_dir), is_rhand=side=='right', use_pca=False, flat_hand_mean=False)
    for module in ('smplx.body_models', 'smplx.lbs'):
        p = Path(sys.modules[module].__file__); inputs[str(p)] = artifact(p)
    rows = []; max_fit_difference = 0.
    for sid in SUPPORTS:
        record = records[sid]
        require(record['user_id'] == 's04' and record['action'].startswith('grab ') and sid != QUERY, 'Independent support identity violation')
        paths = {k: STAGING/record['files'][k] for k in ('motion', 'articulated_object_motion')}
        for p in paths.values():
            entry = next(x for x in record['provenance']['source_files'] if x['local_path'] == str(p.relative_to(STAGING)))
            require(sha(p) == entry['sha256'], 'Released motion changed')
            inputs[str(p)] = artifact(p)
        hands = np.load(paths['motion'], allow_pickle=True).item(); obj = np.load(paths['articulated_object_motion'], allow_pickle=False)
        geom = source_geometry(record, inputs); centers = source_centers(obj, geom); wrists = {}
        for side, model in models.items():
            h = hands[side]
            with torch.no_grad():
                decoded = model(global_orient=torch.as_tensor(h['rot']).float(), hand_pose=torch.as_tensor(h['pose']).float(),
                                betas=torch.as_tensor(h['shape']).float()[None].expand(len(obj), -1), transl=torch.as_tensor(h['trans']).float())
            wrists[side] = decoded.joints[:,0].numpy()
        f, dl, dr = balance(wrists['left'], wrists['right'], centers)
        cached = STAGING/f'data/processed/humanoid_source/arctic_scale100/{sid.replace("/", "__")}/body_decode_run01/source_decode.json'
        receipt = json.loads(cached.read_text()); body_file = verify(receipt['motion']); inputs[str(cached)] = artifact(cached); inputs[str(body_file)] = artifact(body_file)
        require(receipt['sample_id'] == sid and receipt['user_id'] == 's04', 'Body crosscheck source differs')
        for row in receipt['source_artifacts']:
            if Path(row['path']).name.endswith(('.mano.npy', '.object.npy', '.smplx.npy')):
                p = verify(row); inputs[str(p)] = artifact(p)
        body = np.load(body_file, allow_pickle=False)['smplx_joints_world_m']
        body_f, _, _ = balance(body[:,20], body[:,21], centers)
        difference = max(float(np.linalg.norm(wrists[side]-body[:,index], axis=1).max()) for side,index in [('left',20),('right',21)])
        max_fit_difference = max(max_fit_difference, difference)
        array_path = out/f'{sid.replace("/", "__")}_measurements.npz'
        np.savez_compressed(array_path, source_frame_index=np.arange(len(obj)), left_wrist_m=wrists['left'], right_wrist_m=wrists['right'],
                            object_surface_centroid_m=centers, right_proximity_share=f, left_distance_m=dl, right_distance_m=dr)
        rows.append({'sample_id': sid, 'user_id': 's04', 'semantic_action': record['action'], 'frames': len(obj),
                     'median_right_proximity_share': float(np.median(f)), 'p10_p90': np.quantile(f,[.1,.9]).tolist(),
                     'smplx_crosscheck_median': float(np.median(body_f)), 'mano_smplx_wrist_difference_max_m': difference,
                     'object_geometry': geom, 'measurements': artifact(array_path)})
    bounds = [min(x['median_right_proximity_share'] for x in rows), max(x['median_right_proximity_share'] for x in rows)]
    query_geometry = source_geometry(records[QUERY], inputs)  # geometry only; no query hand/object trajectory read
    report = {'schema': SCHEMA, 'clip_id': 411, 'query': QUERY, 'user_id': 's04', 'criteria_mode': 'EXPERIMENTAL_V1',
        'feature': 'median(d_left/(d_left+d_right))', 'distance_reference': 'anatomical MANO wrist joint0 to whole articulated visual surface-area centroid',
        'source_window': 'all original rows of each independent grab recording; no temporal resampling or capture-speed inference',
        'robot_window': 'all saved trace rows, including initial_settle, without outcome/contact/phase filtering',
        'frozen_bounds_inclusive': bounds, 'bound_basis': 'minimum and maximum of three independent support medians; no model observation',
        'supports': rows, 'query_object_geometry': query_geometry,
        'fit_crosscheck_max_wrist_difference_m': max_fit_difference,
        'limitations': ['Empirical context-consistency proxy, not proof of stable preference/personality or population validity.',
                       'Different object affordances and recording durations can affect the descriptor; three recordings are a small support set.',
                       'No contact role, contact force, grasp success or demographic behavior is inferred.',
                       'Human anatomical wrist and native wrist-axis origins are a declared homologous landmark adapter, not identical morphology.',
                       'Source-model disagreement is reported as sensitivity, not a certified uncertainty bound or widened acceptance interval.'],
        'inputs': list(inputs.values()), 'query_motion_read': False, 'robot_trace_read': False,
        'api_calls': 0, 'simulations': 0, 'source_parameter_decodes': 6}
    for row in inputs.values(): verify(row)
    write(out/'calibration.json', report)
    public_path = REPO/'reports/v2d_criteria_prompt_completion_20261114/manipulation/run03/clip411/public_input.json'
    public = json.loads(public_path.read_text())
    for i, row in enumerate(rows):
        event = (f"Independent released history {row['sample_id']} ({row['semantic_action']}), {row['frames']} frames: "
                 f"median right-hand proximity share {row['median_right_proximity_share']:.6f}; defined as left wrist-to-object-surface-centroid "
                 'distance divided by the sum of left and right distances. This is a measured geometry descriptor, not contact load or a stated preference.')
        public['user_evidence']['memories'].append({'evidence_id': f'measured-grab-{i}', 'user_id': 'arctic:s04', 'event': event,
            'source_kind': 'verified_user_record', 'source_ref': 'sha256:'+row['measurements']['sha256'], 'task_scope': 'dataset:arctic', 'event_time': None})
    # Future-only scope is a sidecar field. The public loader deliberately
    # rejects arbitrary top-level fields, including an extra scope flag.
    public['personalized_instruction'] += '\nMeasured independent grab history:\n'+'\n'.join(
        m['event'] for m in public['user_evidence']['memories'] if m['evidence_id'].startswith('measured-grab'))
    write(out/'public_input.json', public)
    sys.path.insert(0, str(REPO))
    from v2d_profile_handoff import load_public_handoff
    from persona_bridge.memory import validate_user_evidence
    from persona_bridge.profiles import normalize_profile
    load_public_handoff(out/'public_input.json', 411, REPO)
    validate_user_evidence(public['user_evidence']); normalize_profile(public['profile'])
    write(out/'public_validation.json', {'public_input': artifact(out/'public_input.json'), 'load_public_handoff': 'PASS',
        'validate_user_evidence': 'PASS', 'normalize_profile': 'PASS', 'future_input_not_original_request': True})
    (out/'prompt.txt').write_text(public['raw_instruction']+'\n\n'+'\n'.join(m['event'] for m in public['user_evidence']['memories'] if m['evidence_id'].startswith('measured-grab'))+'\n')
    print(json.dumps({'calibration': artifact(out/'calibration.json'), 'bounds': bounds}))


def matrix(position, quat):
    q = np.asarray(quat, dtype=float)
    require(q.shape == (4,) and np.isfinite(q).all() and np.linalg.norm(q) > 0, 'Invalid wxyz orientation')
    t = np.eye(4); t[:3,:3] = Rotation.from_quat(q[[1,2,3,0]]).as_matrix(); t[:3,3] = position
    require(np.isfinite(t).all(), 'Nonfinite body pose')
    return t


def compile_geometry(calibration, candidate, out):
    from pxr import Usd, UsdGeom, UsdPhysics
    c = json.loads(calibration.read_text()); spec_path = candidate/'g1_candidate.json'; spec = json.loads(spec_path.read_text())
    require(spec['number'] == 411 and spec['source']['source_sample']['sample_id'] == QUERY and spec['base_mode'] == 'fixed', 'Wrong native source scene')
    scene = candidate/spec['scene']; require(sha(scene) == spec['scene_sha256'], 'Frozen native scene changed')
    for row in spec['asset_dependencies']: verify(row)
    stage = Usd.Stage.Open(str(scene)); cache = UsdGeom.XformCache()
    require(UsdGeom.GetStageMetersPerUnit(stage) == 1., 'Native scene is not in metres')
    inputs = [artifact(spec_path), artifact(scene)]
    for layer in stage.GetUsedLayers():
        if layer.realPath: inputs.append(artifact(layer.realPath))
    def world(prim): return np.asarray(cache.GetLocalToWorldTransform(prim),dtype=float).T
    def frame(p,q):
        v=q.Get(); return matrix(p.Get(), [v.GetReal(),*v.GetImaginary()])
    joints=[]
    for prim in Usd.PrimRange(stage.GetPrimAtPath(spec['robot_path']), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdPhysics.Joint): continue
        j=UsdPhysics.Joint(prim); a,b=j.GetBody0Rel().GetTargets(),j.GetBody1Rel().GetTargets()
        if not a:
            require(prim.IsA(UsdPhysics.FixedJoint) and list(map(str,b))==[spec['pelvis_body']], 'Unexpected root joint'); continue
        require(len(a)==len(b)==1, 'Malformed joint')
        rev=prim.IsA(UsdPhysics.RevoluteJoint)
        require(rev or prim.IsA(UsdPhysics.FixedJoint), 'Unsupported native joint')
        row={'name':prim.GetName(),'body0':str(a[0]),'body1':str(b[0]),'frame0':frame(j.GetLocalPos0Attr(),j.GetLocalRot0Attr()).tolist(),
             'frame1':frame(j.GetLocalPos1Attr(),j.GetLocalRot1Attr()).tolist(), 'revolute':rev}
        if rev:
            r=UsdPhysics.RevoluteJoint(prim); row.update(axis=r.GetAxisAttr().Get(),limits_rad=np.deg2rad([r.GetLowerLimitAttr().Get(),r.GetUpperLimitAttr().Get()]).tolist())
        joints.append(row)
    require(len([j for j in joints if j['revolute']]) == 73, 'Native joint inventory differs')
    geometry={}; comparisons=[]
    for part, body in zip(('bottom','top'),spec['object_bodies']):
        vertices=[]; faces=[]; n=0; body_world=world(stage.GetPrimAtPath(body))
        for prim in Usd.PrimRange(stage.GetPrimAtPath(body),Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh) or prim.HasAPI(UsdPhysics.CollisionAPI): continue
            ancestor=prim.GetParent()
            while ancestor and not ancestor.HasAPI(UsdPhysics.RigidBodyAPI): ancestor=ancestor.GetParent()
            if str(ancestor.GetPath()) != body: continue
            mesh=UsdGeom.Mesh(prim); require(set(mesh.GetFaceVertexCountsAttr().Get())=={3},'Nontriangle visual')
            v=np.asarray(mesh.GetPointsAttr().Get(),dtype=float); t=np.linalg.inv(body_world)@world(prim)
            vertices.append(v@t[:3,:3].T+t[:3,3]); faces.append(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)+n); n+=len(v)
        require(vertices,'Missing native visual mesh')
        geometry[part]=surface_summary(np.concatenate(vertices),np.concatenate(faces)); source=c['query_object_geometry'][part]
        delta=float(np.linalg.norm(np.asarray(source['centroid_m'])-geometry[part]['centroid_m']))
        relative_area=abs(source['area_m2']-geometry[part]['area_m2'])/source['area_m2']
        require(delta<1e-6 and relative_area<1e-5,'Source/native object centroid representation mismatch')
        comparisons.append({'part':part,'centroid_difference_m':delta,'relative_surface_area_difference':relative_area})
    result={'schema':SCHEMA,'calibration':artifact(calibration),'inputs':inputs,'spec':{'pelvis_body':spec['pelvis_body'],
        'hand_mounts':spec['hand_mounts'],'object_bodies':spec['object_bodies']},'joints':joints,
        'world_from_base':world(stage.GetPrimAtPath(spec['pelvis_body'])).tolist(),'object_geometry':geometry,
        'source_native_visual_mesh_comparison':comparisons,'api_calls':0,'simulations':0,'robot_trace_read':False}
    write(out/'native_geometry.json',result)
    print(json.dumps({'native_geometry':artifact(out/'native_geometry.json'),'comparisons':comparisons}))


def poses(geom, names, values):
    require(len(names)==len(values) and len(set(names))==len(names) and np.isfinite(values).all(),'Invalid measured joint row')
    q=dict(zip(names,values)); require(set(q)=={x['name'] for x in geom['joints'] if x['revolute']},'Measured joint identity differs')
    result={geom['spec']['pelvis_body']:np.asarray(geom['world_from_base'])}; pending=list(geom['joints']); violations=[]
    while pending:
        progress=False
        for j in pending[:]:
            if j['body0'] not in result and j['body1'] not in result: continue
            motion=np.eye(4)
            if j['revolute']:
                value=q[j['name']]; axis=np.eye(3)['XYZ'.index(j['axis'])]; motion[:3,:3]=Rotation.from_rotvec(axis*value).as_matrix()
                if not j['limits_rad'][0]<=value<=j['limits_rad'][1]: violations.append(j['name'])
            t=np.asarray(j['frame0'])@motion@np.linalg.inv(np.asarray(j['frame1']))
            if j['body0'] in result: result[j['body1']]=result[j['body0']]@t
            else: result[j['body0']]=result[j['body1']]@np.linalg.inv(t)
            pending.remove(j);progress=True
        require(progress,'Disconnected native joint graph')
    return result,violations


def verify_archive(anchor, run_path, run_sha):
    """Validate the old archive before the first trajectory read, not a new hash alone."""
    archive=anchor['archives'][0]; path=verify({'path':archive['manifest'],'sha256':archive['manifest_sha256']})
    manifest=json.loads(path.read_text())
    require(manifest['schema_version']=='v2d-action-archive/1' and manifest['clip_id']==411 and
        Path(manifest['source_run_dir']).resolve()==run_path.parent.resolve() and
        manifest['original_attempt']==run_path.parent.name and manifest['run_id']==run_path.parent.parent.name and
        manifest['status']=='ARCHIVED' and manifest['valid_executions']==1 and not manifest['missing_evidence'], 'Archive/source run binding differs')
    files={x['source_relative']:x for x in manifest['files']}
    require(len(files)==len(manifest['files']) and files['run.json']['source_sha256']==run_sha,'Archive original run hash differs')
    # The immutable staging archive is a linked Git-tracked artifact in this workspace.
    git_root=subprocess.run(['git','-C',str(path.parent),'rev-parse','--show-toplevel'],capture_output=True,text=True)
    git_receipt={'status':'HISTORICAL_MANIFEST_HASH_ANCHOR'}
    if git_root.returncode==0:
        root=Path(git_root.stdout.strip()); relative=path.resolve().relative_to(root.resolve())
        blob=subprocess.run(['git','-C',str(root),'show','HEAD:'+str(relative)],capture_output=True)
        if blob.returncode==0:
            require(blob.stdout==path.read_bytes(),'Historical manifest differs from committed bytes')
            git_receipt={'status':'GIT_COMMITTED_MANIFEST_BYTES_MATCH','repository':str(root),'relative':str(relative)}
    retained=[]
    required = list(archive['data_files']) + [files[name] for name in ('run.json','arctic/job/contract.json')]
    for entry in required:
        recorded=files[entry['source_relative']]
        require(recorded['source_sha256']==entry['source_sha256']==entry['stored_sha256']==recorded['stored_sha256'] and
            recorded['archive_relative']==entry['archive_relative'],'Archive measurement hash or identity differs')
        for p in (run_path.parent/entry['source_relative'],path.parent/entry['archive_relative']):
            verify({'path':str(p),'sha256':entry['source_sha256']});retained.append(artifact(p))
    return path,retained,git_receipt


def score(calibration, geometry, snapshot, out):
    c=json.loads(calibration.read_text());g=json.loads(geometry.read_text());verify(g['calibration'])
    require(g['calibration']['sha256']==sha(calibration),'Geometry calibrated against different source envelope')
    for row in c['inputs']+g['inputs']:verify(row)
    rows=list(csv.DictReader(snapshot.open())); row=next(x for x in rows if int(x['clip_id'])==411)
    require(row['valid']=='True' and row['dataset']=='arctic','Saved source is not valid')
    run_path=verify({'path':row['report'],'sha256':row['run_sha256']}); run=json.loads(run_path.read_text())
    anchor_path=REPO/'reports/v2d_offline_persona_20261114/criteria_evidence_final.json'
    anchor=next(x for x in json.loads(anchor_path.read_text())['rows'] if int(x['clip_id'])==411)
    require(anchor['report']==str(run_path) and anchor['run_sha256']==row['run_sha256'],'Historical source run binding differs')
    manifest_path,retained,git_receipt=verify_archive(anchor,run_path,row['run_sha256'])
    contract_path=run_path.parent/'arctic/job/contract.json'; contract=json.loads(contract_path.read_text())
    verify(run['metrics']['native_checker']['contract'])
    require(contract['number']==411 and contract['candidate_spec'] in g['inputs'], 'Actual run used a different native candidate')
    trace=run_path.parent/'arctic/episode/trace.jsonl.gz'
    require(any(x['path']==str(trace) for x in retained),'Trace lacks a prior archive hash')
    left=[];right=[];centers=[];times=[];fk_errors=[];phases={};joint_violations={};contact_invalid=0
    bodies=g['spec']['object_bodies'];mounts=g['spec']['hand_mounts'];bgeom=g['object_geometry']['bottom'];tgeom=g['object_geometry']['top']
    with gzip.open(trace,'rt') as f:
        for line in f:
            x=json.loads(line);t=float(x['t']);require(np.isfinite(t) and (not times or t>times[-1]),'Invalid measured clock')
            fk,violations=poses(g,x['joint_names'],x['joint_positions'])
            for name in violations:joint_violations[name]=joint_violations.get(name,0)+1
            actual=x['bodies'][mounts['right']['palm_body']];measured=matrix(actual['position_m'],actual['quaternion_wxyz'])
            fk_errors.append(float(np.linalg.norm(measured[:3,3]-fk[mounts['right']['palm_body']][:3,3])))
            # Both wrist locations use the same unchanged native joint-frame FK;
            # independently measured right-palm residual is retained as a check.
            left.append(fk[mounts['left']['wrist_body']][:3,3]);right.append(fk[mounts['right']['wrist_body']][:3,3])
            part_centers=[]
            for body,part in zip(bodies,(bgeom,tgeom)):
                state=x['bodies'][body];p=matrix(state['position_m'],state['quaternion_wxyz']);part_centers.append(p[:3,:3]@part['centroid_m']+p[:3,3])
            centers.append((part_centers[0]*bgeom['area_m2']+part_centers[1]*tgeom['area_m2'])/(bgeom['area_m2']+tgeom['area_m2']))
            times.append(t);phases[x['phase']]=phases.get(x['phase'],0)+1;contact_invalid+=not x['contact_measurements_valid']
    values,dl,dr=balance(left,right,centers);value=float(np.median(values));bounds=c['frozen_bounds_inclusive'];passed=classify(value,bounds)
    # Conservative landmark sensitivity uses observed source-fit disagreement +
    # observed right-palm FK residual. It is not a guaranteed error bound.
    epsilon=c['fit_crosscheck_max_wrist_difference_m']+max(fk_errors)
    lower=np.maximum(dl-epsilon,0)/(np.maximum(dl-epsilon,0)+dr+epsilon)
    upper=(dl+epsilon)/(dl+epsilon+np.maximum(dr-epsilon,0))
    sensitivity=[float(np.median(lower)),float(np.median(upper))]
    np.savez_compressed(out/'measured_geometry.npz',t_s=times,left_wrist_m=left,right_wrist_m=right,
        object_surface_centroid_m=centers,right_proximity_share=values,left_distance_m=dl,right_distance_m=dr,right_palm_fk_residual_m=fk_errors)
    result={'schema':SCHEMA,'clip_id':411,'dataset':'arctic','status':'SCORED','criteria_mode':'EXPERIMENTAL_V1',
        'persona_constraints_pass':passed,'task_success_original':run['task_success'],'physical_quality_original':run['physical_quality'],
        'original_persona_success':run['persona_success'],'original_scores_changed':False,'feature_value':value,'frozen_bounds_inclusive':bounds,
        'full_trace_rows':len(times),'phase_rows_all_included':phases,'rows_dropped':0,'raw_contact_invalid_rows':contact_invalid,
        'actual_joint_limit_excursion_counts_no_clamping':joint_violations,'right_palm_fk_residual_max_m':max(fk_errors),
        'right_palm_fk_residual_median_m':float(np.median(fk_errors)),'landmark_sensitivity_m':epsilon,'feature_sensitivity_interval':sensitivity,
        'score_stable_over_reported_sensitivity':bool((passed and bounds[0]<=sensitivity[0] and sensitivity[1]<=bounds[1]) or
            (not passed and (sensitivity[1]<bounds[0] or sensitivity[0]>bounds[1]))),
        'numeric_controls':{'left_right_swap':{'feature_value':float(np.median(1-values)),
            'persona_constraints_pass':classify(float(np.median(1-values)),bounds),'kind':'offline label-swap diagnostic, not another execution'},
            'outside_low':{'feature_value':float(np.nextafter(bounds[0],-np.inf)),'pass':classify(float(np.nextafter(bounds[0],-np.inf)),bounds)},
            'outside_high':{'feature_value':float(np.nextafter(bounds[1],np.inf)),'pass':classify(float(np.nextafter(bounds[1],np.inf)),bounds)}},
        'calibration':artifact(calibration),'native_geometry':artifact(geometry),'snapshot':artifact(snapshot),'source_run':artifact(run_path),
        'historical_archive_manifest':artifact(manifest_path),'archive_git_anchor':git_receipt,'historical_evidence_index':artifact(anchor_path),'retained_inputs':retained,
        'measurements':artifact(out/'measured_geometry.npz'),'script':artifact(__file__),
        'actor_received_new_measured_history':False,'future_public_input':artifact(calibration.parent/'public_input.json'),
        'limitations':c['limitations']+['Saved model request did not contain these new measured history descriptors; this is a retrospective geometric score, not a new conditioned trial.',
            'Left wrist is reconstructed from measured joints, not independently observed. Right-palm residual checks the common native FK chain only.'],
        'api_calls':0,'new_model_calls':0,'simulations':0,'new_robot_actions':0}
    for item in retained:verify(item)
    write(out/'summary.json',{'schema':SCHEMA,'rows':[result],'scored':1,'persona_pass':int(passed),'persona_fail':int(not passed),'api_calls':0,'simulations':0})
    print(json.dumps({k:result[k] for k in ('feature_value','frozen_bounds_inclusive','persona_constraints_pass','full_trace_rows','right_palm_fk_residual_max_m','feature_sensitivity_interval')}))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['calibrate','geometry','score']);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--calibration',type=Path);p.add_argument('--geometry',type=Path)
    p.add_argument('--candidate',type=Path,default=STAGING/'validation_runs/arctic411_immutable_controls_20261113_run01/candidate')
    p.add_argument('--snapshot',type=Path,default=REPO/'reports/v2d_paused_summary_20261114/sample_status_700.csv');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    if a.mode=='calibrate':calibrate(a.out)
    elif a.mode=='geometry':compile_geometry(a.calibration,a.candidate,a.out)
    else:score(a.calibration,a.geometry,a.snapshot,a.out)


if __name__=='__main__':main()
