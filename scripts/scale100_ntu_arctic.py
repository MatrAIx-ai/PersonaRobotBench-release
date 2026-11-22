#!/usr/bin/env python3
"""Bounded authorized NTU/ARCTIC expansion; frozen pilot rows stay unchanged.

Writes only additive raw files and outputs/scale100 candidate manifests. No GPU,
formal manifest updates, full archives, credential logging or raw overwrites.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.parse
import urllib.request
import zipfile
import zlib

import numpy as np
import requests

from acquire_group_b import HTTPRangeFile, NTU_ARCHIVE_ID, NTU_ARCHIVE_SIZE, skeleton_check
from ntu_authorized_download import AuthorizedRangeFile, login_and_find, official_request, check_video
from arctic_authorized_acquire import RangeZip, official_session
from arctic_prepare_selected import link

ROOT = Path(__file__).resolve().parents[1]
NTU_PATTERN = re.compile(r"(S\d{3})(C\d{3})(P\d{3})(R\d{3})(A\d{3})")
ARCTIC_SUFFIXES = ("mano", "object", "smplx", "egocam.dist")
OBJECTS = {"box", "ketchup", "laptop", "capsulemachine"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def event(directory, value):
    value = {"utc": datetime.now(timezone.utc).isoformat(), **value}
    with (directory / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(value) + "\n")
    print(json.dumps(value), flush=True)


def info_row(info):
    return {"member": info.filename, "bytes": info.file_size,
            "compressed_bytes": info.compress_size, "crc32": f"{info.CRC:08x}"}


def choose_ntu(names, rgb_names, missing, old_ids, count=100):
    """One setup/view/repetition, shared actions, six original performers."""
    pool = {}
    rgb = {Path(name).name.removesuffix("_rgb.avi") for name in rgb_names}
    for name in names:
        sid = Path(name).stem
        m = NTU_PATTERN.fullmatch(sid)
        if (m and m[1] == "S018" and m[2] == "C003" and m[4] == "R001"
                and sid not in missing and sid in rgb):
            pool[sid] = m.groups()
    if len(old_ids) != len(set(old_ids)) or not set(old_ids) <= pool.keys():
        raise ValueError("Frozen NTU pilot is missing from the verified common source pool")
    users = sorted({parts[2] for parts in pool.values()})
    common = set.intersection(*[{p[4] for p in pool.values() if p[2] == user} for user in users])
    chosen = list(old_ids)
    for action in sorted(common):
        for user in users:
            sid = f"S018C003{user}R001{action}"
            if sid not in chosen:
                chosen.append(sid)
            if len(chosen) == count:
                return chosen
    raise ValueError("Insufficient shared-action NTU pool")


def choose_arctic(names, old_ids, count=100, excluded_ids=()):
    grouped = {}
    for name in names:
        for suffix in ARCTIC_SUFFIXES:
            m = re.fullmatch(r"(?:.*/)?raw_seqs/(s\d{2}/[^/]+)\." + re.escape(suffix) + r"\.npy", name)
            if m:
                grouped.setdefault(m[1], set()).add(suffix)
    pool = {sid for sid, suffixes in grouped.items() if len(suffixes) == 4
            and sid.split("/")[1].split("_")[0] in OBJECTS
            and re.fullmatch(r"s\d{2}/[a-z]+_(grab|use)_\d+", sid)}
    official_old = {sid for sid in old_ids if sid != "s7/box_grab_01"}
    if len(old_ids) != len(set(old_ids)) or not official_old <= pool:
        raise ValueError("Frozen ARCTIC pilot not preserved in official source pool")
    if set(excluded_ids) & set(old_ids):
        raise ValueError("Exclusion cannot discard a frozen pilot record")
    pool -= set(excluded_ids)
    selected = list(old_ids)
    while len(selected) < count:
        available = pool - set(selected)
        if not available:
            raise ValueError("Insufficient complete ARCTIC parameter sequences")
        users = Counter(s.split("/")[0] for s in selected)
        actions = Counter("_".join(s.split("/")[1].split("_")[:2]) for s in selected)
        pairs = Counter((s.split("/")[0], "_".join(s.split("/")[1].split("_")[:2])) for s in selected)
        def key(sid):
            user, sequence = sid.split("/")
            obj, action, repetition = sequence.split("_")
            return (users[user], pairs[user, obj + "_" + action], actions[obj + "_" + action], int(repetition), sid)
        selected.append(min(available, key=key))
    return selected


def retain_member(archive, name, path, archive_name):
    """CRC/size-check existing bytes; download only a missing selected member."""
    info = archive.getinfo(name)
    if info.file_size > 32_000_000 or info.compress_size > 16_000_000:
        raise ValueError("Selected member exceeds per-file budget")
    reused = path.exists()
    if reused:
        payload = path.read_bytes()
    else:
        for attempt in range(3):
            try:
                payload = archive.read(info)
                break
            except (OSError, requests.RequestException):
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError("Source member CRC/size mismatch; existing original will not be overwritten")
    if not reused:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(payload)
    return {"archive_name": archive_name, "archive_member": name,
            "local_path": str(path.relative_to(ROOT)), "bytes": len(payload),
            "compressed_bytes": info.compress_size, "zip_crc32": f"{info.CRC:08x}",
            "sha256": digest(path), "reused_original": reused,
            "acquisition": "Exact authorized HTTP 206 ZIP member; CRC verified"}


class BoundedArcticRange(RangeZip):
    def _request(self, start, end):
        if end - start + 1 > 16_000_000 or self.bytes_received + end - start + 1 > 300_000_000:
            raise ValueError("Bounded ARCTIC range budget exceeded")
        return super()._request(start, end)


def ntu_archives(credentials):
    session = requests.Session()
    name = "nturgbd_rgb_s018.zip"
    url, _ = login_and_find(session, credentials, name)
    response = official_request(session, "GET", url, stream=True)
    if response.headers.get("Accept-Ranges") != "bytes":
        response.close()
        raise RuntimeError("NTU RGB archive has no range support")
    size = int(response.headers["Content-Length"])
    response.close()
    rgb_stream = AuthorizedRangeFile(session, url, size, max_bytes=800_000_000)
    rgb = zipfile.ZipFile(rgb_stream)
    public = f"https://drive.usercontent.google.com/uc?id={NTU_ARCHIVE_ID}&export=download"
    with urllib.request.urlopen(public, timeout=30) as response:
        page = response.read(100_000).decode()
    pairs = re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]+)"', page)
    if not pairs:
        raise RuntimeError("Official public skeleton confirmation form changed")
    url = "https://drive.usercontent.google.com/download?" + urllib.parse.urlencode(pairs)
    skeleton_stream = HTTPRangeFile(url, NTU_ARCHIVE_SIZE)
    skeleton = zipfile.ZipFile(skeleton_stream)
    return rgb, rgb_stream, skeleton, skeleton_stream


def verify_old(records):
    for row in records:
        for value in row["files"].values():
            if not (ROOT / value).is_file():
                raise ValueError("Frozen source file missing")
        for item in row["provenance"].get("source_files", []):
            if digest(ROOT / item["local_path"]) != item["sha256"]:
                raise ValueError("Frozen source hash changed")
        if "skeleton_sha256" in row["provenance"]:
            if digest(ROOT / row["files"]["skeleton"]) != row["provenance"]["skeleton_sha256"]:
                raise ValueError("Frozen skeleton hash changed")


def new_manifest(original, records):
    result = copy.deepcopy(original)
    result.update(samples=records, status="media_verified", sample_limit=100,
                  pilot_phase="expanded_100", indexed_count=len(records), media_verified_count=len(records))
    result.pop("pilot_limit", None)
    result["access_notes"] = [
        "Expanded selection preserves every frozen pilot10 record byte-for-byte as a JSON value.",
        "Only selected source ZIP members acquired by exact HTTP ranges; full archives and unselected media were not downloaded.",
        "Raw inputs and derived data remain local and license-restricted. No GPU, retarget or Isaac execution in this acquisition stage.",
        "Original identity/action labels retained; unprovided participant attributes are not inferred."]
    return result


def ntu(directory, original, execute):
    rgb, rgb_stream, skeleton, skeleton_stream = ntu_archives(ROOT / ".tools/credentials/dataset_accounts.json")
    rgb_names = {Path(n).name.removesuffix("_rgb.avi"): n for n in rgb.namelist() if n.endswith("_rgb.avi")}
    skeleton_names = {Path(n).stem: n for n in skeleton.namelist() if n.endswith(".skeleton")}
    old_ids = [s["sample_id"] for s in original["samples"]]
    missing = set((ROOT / "data/raw/ntu120/missing_skeletons.txt").read_text().split())
    chosen = choose_ntu(skeleton.namelist(), rgb.namelist(), missing, old_ids)
    additions = [sid for sid in chosen if sid not in old_ids]
    plan = {"dataset": "ntu120", "selected_ids": chosen, "old_ids": old_ids,
            "new_samples": len(additions), "user_counts": dict(Counter(NTU_PATTERN.fullmatch(s)[3] for s in chosen)),
            "action_counts": dict(Counter(NTU_PATTERN.fullmatch(s)[5] for s in chosen)),
            "selection_rule": "Preserve frozen ten; S018/C003/R001, round-robin six performers over shared official action IDs, excluding missing skeletons.",
            "new_rgb_compressed_bytes": sum(rgb.getinfo(rgb_names[s]).compress_size for s in additions),
            "new_rgb_original_bytes": sum(rgb.getinfo(rgb_names[s]).file_size for s in additions),
            "new_skeleton_compressed_bytes": sum(skeleton.getinfo(skeleton_names[s]).compress_size for s in additions),
            "new_skeleton_original_bytes": sum(skeleton.getinfo(skeleton_names[s]).file_size for s in additions),
            "selected_members": {s: {"rgb": info_row(rgb.getinfo(rgb_names[s])), "skeleton": info_row(skeleton.getinfo(skeleton_names[s]))} for s in chosen}}
    if plan["new_rgb_compressed_bytes"] > 750_000_000:
        raise ValueError("Selected RGB exceeds 750 MB bounded transfer budget")
    save(directory / "selection.json", plan)
    print(json.dumps({k:v for k,v in plan.items() if k not in {"selected_members", "selected_ids", "old_ids"}}), flush=True)
    if not execute:
        return
    labels = {f"A{int(n):03d}": text.strip().rstrip(".") for n,text in re.findall(r"\* A(\d+)\. ([^\n]+)", (ROOT / "data/raw/ntu120/README.md").read_text())}
    records = copy.deepcopy(original["samples"])
    previous_path=directory/'progress_manifest.json'
    previous={r['sample_id']:r for r in json.loads(previous_path.read_text())['samples']} if previous_path.exists() else {}
    for sid in additions:
        started = time.monotonic()
        try:
            if sid in previous:
                cached=previous[sid]
                verify_old([cached])
                if cached['provenance']['rgb']['video_validation']['full_decode']!='PASS' or cached['provenance']['rgb']['preview']['full_decode']!='PASS':
                    raise ValueError('Cached media has no complete decode evidence')
                records.append(cached)
                event(directory,{'sample_id':sid,'status':'SKIP_VERIFIED','reason':'Existing source/preview hashes and prior complete decode verified'})
                continue
            m = NTU_PATTERN.fullmatch(sid)
            skel = ROOT / "data/raw/ntu120/skeletons" / (sid + ".skeleton")
            skel_prov = retain_member(skeleton, skeleton_names[sid], skel, "nturgbd_skeletons_s018_to_s032.zip")
            validation = skeleton_check(skel)
            if set(validation["body_count_distribution"]) != {1} or set(validation["joint_count_distribution"]) != {25}:
                raise ValueError("Expanded selected skeleton does not have exactly one 25-joint body each frame")
            video = ROOT / "data/raw/ntu120/authorized_rgb" / (sid + "_rgb.avi")
            rgb_prov = retain_member(rgb, rgb_names[sid], video, "nturgbd_rgb_s018.zip")
            checked = check_video(video)
            preview = ROOT / "data/pilot/ntu120/videos" / (sid + ".mp4")
            if not preview.exists():
                tmp = preview.with_name(preview.stem + ".scale100.part.mp4")
                subprocess.run(["ffmpeg","-v","error","-n","-i",str(video),"-an","-vf","scale=-2:540","-c:v","libx264","-crf","23","-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart","-threads","2",str(tmp)], check=True, capture_output=True, timeout=180)
                tmp.rename(preview)
            preview_check = check_video(preview)
            if preview_check["decoded_frames"] != checked["decoded_frames"]:
                raise ValueError("Preview frame count mismatch")
            files = {"skeleton":str(skel.relative_to(ROOT)),"video":str(video.relative_to(ROOT)),"video_preview":str(preview.relative_to(ROOT))}
            record = {"sample_id":sid,"user_id":m[3],"source_subject_id":m[3],"action":labels[m[5]],"instruction":labels[m[5]],"source_file":files["skeleton"],"files":files,"start_time":None,"end_time":None,"num_frames":validation["num_frames"],"available_modalities":["skeleton_3d","rgb"],"dataset_modalities":["rgb","depth","infrared","skeleton_3d"],"available_user_metadata":[],"explicit_persona":{},"condition":{"setup":m[1],"camera":m[2],"replication":m[4]},"media_status":"media_verified","license":original["samples"][0]["license"],"clip_start_time":0.,"clip_end_time":checked["duration_seconds"],"provenance":{"annotation_url":original["samples"][0]["provenance"]["annotation_url"],"annotation_sha256":digest(ROOT/'data/raw/ntu120/README.md'),"source_commit":original["samples"][0]["provenance"]["source_commit"],"source_url":"https://rose1.ntu.edu.sg/dataset/actionRecognition/","archive_member":skeleton_names[sid],"skeleton_sha256":validation["sha256"],"video_sha256":checked["sha256"],"source_action_class":m[5],"source_video_id":m[1]+m[3]+m[4]+m[5],"instruction_origin":"benchmark_template_from_released_action_label","selection_rule":plan["selection_rule"],"timing":"No skeleton timestamps; RGB container times do not establish cross-modal synchronization.","skeleton_validation":validation,"rgb":{"video_validation":checked,"skeleton_frames":validation["num_frames"],"video_skeleton_frame_count_equal":checked["decoded_frames"]==validation["num_frames"],"preview":{"local_path":files['video_preview'],**preview_check,"transformation":"H.264 CRF23, height540, all RGB frames, no audio"}},"source_files":[skel_prov,rgb_prov,{"local_path":files['video_preview'],"sha256":preview_check['sha256'],"role":"browser_preview_transcode"}]}}
            records.append(record)
            save(directory / "progress_manifest.json", new_manifest(original, records))
            save(directory / "transfer_progress.json", {"rgb_body_bytes_current_process":rgb_stream.transferred,"rgb_ranges_current_process":rgb_stream.ranges,"skeleton_body_bytes_current_process":sum(r['bytes'] for r in skeleton_stream.requests),"skeleton_ranges_current_process":skeleton_stream.requests,"full_archive_downloaded":False,"earlier_failed_attempt_transfer_total":"not persisted; completed original payload hashes retained in progress manifest"})
            event(directory,{"sample_id":sid,"status":"PASS","frames":validation['num_frames'],"seconds":time.monotonic()-started})
        except Exception as exc:
            event(directory,{"sample_id":sid,"status":"FAIL","error_type":type(exc).__name__,"message":"Acquisition or validation failed; inspect retained stage artifacts; no source overwritten"})
            raise RuntimeError("Selected NTU sample failed; retained artifacts and sanitized event log") from None
    save(directory / "transfer.json", {"rgb_body_bytes":rgb_stream.transferred,"rgb_ranges":rgb_stream.ranges,"skeleton_body_bytes":sum(r['bytes'] for r in skeleton_stream.requests),"skeleton_ranges":skeleton_stream.requests,"full_archive_downloaded":False})
    save(directory / "ready_manifest.json", new_manifest(original,records))


def arctic(directory, original, execute):
    opener,post = official_session(ROOT / ".tools/credentials/dataset_accounts.json")
    urls = (ROOT / "data/raw/arctic/misc.txt").read_text().splitlines()
    archives = {}
    for label in ("raw_seqs.zip", "meta.zip"):
        url = next(u for u in urls if u.endswith(label))
        stream = BoundedArcticRange(opener,url,post)
        archives[label] = (zipfile.ZipFile(stream),stream)
    raw = archives['raw_seqs.zip'][0]; meta = archives['meta.zip'][0]
    old_ids = [r['sample_id'] for r in original['samples']]
    exclusion_file=directory/'excluded_samples.json'
    exclusions=json.loads(exclusion_file.read_text()) if exclusion_file.exists() else []
    chosen = choose_arctic(raw.namelist(),old_ids,excluded_ids=[r['sample_id'] for r in exclusions])
    new = [sid for sid in chosen if sid not in old_ids]
    def member(sid,suffix):
        return next(n for n in raw.namelist() if n.endswith(f'raw_seqs/{sid}.{suffix}.npy'))
    subject_names = {sid.split('/')[0] for sid in chosen if sid != 's7/box_grab_01'}
    templates = [n for n in meta.namelist() if n in {f'meta/subject_vtemplates/{s}.obj' for s in subject_names}]
    new_meta = [n for n in templates if not (ROOT/'data/raw/arctic_authorized'/n).exists()]
    plan={'dataset':'arctic','selected_ids':chosen,'old_ids':old_ids,'new_samples':len(new),'user_counts':dict(Counter(s.split('/')[0] for s in chosen)), 'selection_rule':'Preserve frozen ten including unaliased author s7; balance official subjects and grab/use object actions across existing verified box/ketchup/laptop/capsulemachine assets, then released repetition IDs.', 'new_parameters_compressed_bytes':sum(raw.getinfo(member(s,suffix)).compress_size for s in new for suffix in ARCTIC_SUFFIXES),'new_parameters_original_bytes':sum(raw.getinfo(member(s,suffix)).file_size for s in new for suffix in ARCTIC_SUFFIXES),'new_subject_templates_compressed_bytes':sum(meta.getinfo(n).compress_size for n in new_meta),'new_subject_templates_original_bytes':sum(meta.getinfo(n).file_size for n in new_meta),'selected_members':{s:[info_row(raw.getinfo(member(s,suffix))) for suffix in ARCTIC_SUFFIXES] for s in new}}
    plan['excluded_duplicate_sources']=exclusions
    save(directory/'selection.json',plan)
    print(json.dumps({k:v for k,v in plan.items() if k not in {'selected_members','selected_ids','old_ids'}}),flush=True)
    if not execute:return
    rawroot=ROOT/'data/raw/arctic_authorized'
    shared=[]
    for name in templates:
        shared.append(retain_member(meta,name,rawroot/name,'meta.zip'))
    misc=rawroot/'meta/misc.json'; metadata=json.loads(misc.read_text())
    records=copy.deepcopy(original['samples'])
    hmd=ROOT/'data/v2d/arctic_authorized_pilot/human_motion_data'
    author=ROOT/'data/raw/arctic_artigrasp'
    for sid in new:
        started=time.monotonic()
        try:
            uid,seq=sid.split('/'); obj,intent,_=seq.split('_')
            evidence=[];paths={}
            for kind,suffix in [('motion','mano'),('articulated_object_motion','object'),('smplx_body_motion','smplx'),('ego_camera_calibration','egocam.dist')]:
                name=member(sid,suffix);p=rawroot/f'raw_seqs/{sid}.{suffix}.npy'
                evidence.append(retain_member(raw,name,p,'raw_seqs.zip'));paths[kind]=p
            hands=np.load(paths['motion'],allow_pickle=True).item();objects=np.load(paths['articulated_object_motion'],allow_pickle=False)
            body=np.load(paths['smplx_body_motion'],allow_pickle=True).item();camera=np.load(paths['ego_camera_calibration'],allow_pickle=True).item()
            n=len(objects)
            if n<2 or objects.shape!=(n,7) or not np.isfinite(objects).all():raise ValueError('Invalid ARCTIC object parameters')
            for side in ('left','right'):
                for key,shape in [('rot',(n,3)),('pose',(n,45)),('trans',(n,3)),('shape',(10,)),('fitting_err',(n,))]:
                    a=np.asarray(hands[side][key])
                    if a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid ARCTIC MANO parameters')
            for block in (body,camera):
                for value in block.values():
                    a=np.asarray(value)
                    if np.issubdtype(a.dtype,np.number) and not np.isfinite(a).all():raise ValueError('Nonfinite ARCTIC body/camera')
            if np.asarray(body['transl']).shape!=(n,3) or np.asarray(camera['R_k_cam_np']).shape!=(n,3,3) or np.asarray(camera['T_k_cam_np']).shape!=(n,3,1):raise ValueError('ARCTIC body/camera frame mismatch')
            files={k:str(p.relative_to(ROOT)) for k,p in paths.items()}
            files.update(object_mesh_bottom=f'data/raw/arctic_artigrasp/rsc/arctic/{obj}/bottom_watertight_tiny.obj',object_mesh_top=f'data/raw/arctic_artigrasp/rsc/arctic/{obj}/top_watertight_tiny.obj',object_urdf=f'data/raw/arctic_artigrasp/rsc/arctic/{obj}/{obj}.urdf',personalized_body_template=f'data/raw/arctic_authorized/meta/subject_vtemplates/{uid}.obj',subject_metadata=str(misc.relative_to(ROOT)))
            for key in ('object_mesh_bottom','object_mesh_top','object_urdf','personalized_body_template','subject_metadata'):
                path=ROOT/files[key]
                evidence.append({'local_path':files[key],'sha256':digest(path),'bytes':path.stat().st_size,'role':key})
            gender=metadata[uid].get('gender'); persona={'demographics':{'gender':gender}} if gender is not None else {}
            record={'sample_id':sid,'user_id':uid,'source_subject_id':uid,'action':intent+' '+obj,'instruction':None,'source_file':files['motion'],'start_time':0.,'end_time':n/30.,'available_modalities':['mano','articulated_object_motion','object_mesh','smplx','camera_calibration','personalized_body_template'],'available_user_metadata':['gender'] if gender is not None else [],'explicit_persona':persona,'media_status':'media_verified','files':files,'license':original['license'],'metadata':{'source_kind':'released_human_data','instruction_source':None},'target':{'behavior':{'kind':'observed_human_object_manipulation','semantic_action':intent+' '+obj},'motion':{'kind':'released_human_object_motion','human_hand_parameters_file':files['motion'],'object_state_file':files['articulated_object_motion'],'retargeted':False}},'provenance':{'distribution':'Official authorized ARCTIC v1_0 release','source_subject_id':uid,'source_sequence_name':seq,'semantic_label_basis':'Official filename object_intent_repetition; coarse grab/use only','source_files':evidence,'selection_rule':plan['selection_rule'],'license_url':'https://arctic.is.tue.mpg.de/license.html','timing':{'frame_count':n,'frame_range_zero_based_half_open':[0,n],'fps':30.,'fps_source':'External V2D ARCTIC_FPS=30 nominal playback, not independently verified capture timestamps','duration_seconds':n/30.},'units':{'mano_global_translation':'meters, unchanged from released source','object_translation_columns_4_to_6':'millimeters; loader divides by1000','object_articulation_and_axis_angle':'radians'},'validation':{'released_hand_object_body_parameters':'PASS','frame_count':n,'retarget':'NOT_RUN','isaac':'NOT_RUN'},'missing_modalities':['rgb','depth'],'explicit_persona_provenance':{'demographics.gender':{'file':files['subject_metadata'],'sha256':digest(misc),'json_path':f'$.{uid}.gender','value':gender}}}}
            if gender is not None:
                record['persona_evidence']={'demographics':{'source_url':'https://arctic.is.tue.mpg.de/download.php','mapping':'participant_id','source_subject_id':uid,'source_file':files['subject_metadata'],'sha256':digest(misc),'json_path':f'$.{uid}.gender','released_value':gender,'scope':'participant_level_released_metadata'}}
            for suffix in ('mano','object'):link(rawroot/f'raw_seqs/{sid}.{suffix}.npy',hmd/f'arctic/dataset/{sid}.{suffix}.npy')
            records.append(record);save(directory/'progress_manifest.json',new_manifest(original,records))
            event(directory,{'sample_id':sid,'status':'PASS','frames':n,'seconds':time.monotonic()-started})
        except Exception as exc:
            event(directory,{'sample_id':sid,'status':'FAIL','error_type':type(exc).__name__,'message':'Acquisition or parameter validation failed; originals retained'})
            raise RuntimeError('Selected ARCTIC sample failed; retained artifacts and sanitized event log') from None
    save(directory/'transfer.json',{label:{'archive_bytes':stream.size,'received_bytes':stream.bytes_received,'range_requests':stream.requests,'full_archive_downloaded':False} for label,(_,stream) in archives.items()})
    result=new_manifest(original,records)
    result['source_duplicate_exclusions']=exclusions
    groups={}
    for row in records:
        key=tuple(digest(ROOT/row['files'][k]) for k in ('motion','articulated_object_motion'))
        groups.setdefault(key,[]).append(row['sample_id'])
    duplicates=[ids for ids in groups.values() if len(ids)>1]
    if duplicates:raise ValueError('Duplicate MANO/object source tuple remains in candidate selection')
    result['source_tuple_deduplication']={'fields':['motion','articulated_object_motion'],'method':'Original file SHA256 tuple','unique_trajectories':len(groups),'duplicate_groups':duplicates,'identity_aliases_inferred':False}
    save(directory/'ready_manifest.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',choices=('ntu120','arctic'))
    parser.add_argument('--acquire',action='store_true')
    args=parser.parse_args()
    if (ROOT/'.tools/credentials/dataset_accounts.json').stat().st_mode & 0o077:
        raise PermissionError('Credential file must be owner-only')
    directory=ROOT/'outputs/scale100'/args.dataset;directory.mkdir(parents=True,exist_ok=True)
    original=json.loads((ROOT/f'manifests/pilot10/{args.dataset}.json').read_text())
    if len(original['samples'])!=10:raise ValueError('Frozen pilot must contain ten')
    verify_old(original['samples'])
    if (directory/'ready_manifest.json').exists():
        raise FileExistsError('Completed candidate already exists; preserve it')
    (ntu if args.dataset=='ntu120' else arctic)(directory,original,args.acquire)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        import traceback
        location = traceback.extract_tb(exc.__traceback__)[-1]
        print(json.dumps({'status':'FAILED_RETAINED','error_type':type(exc).__name__,
                          'location':Path(location.filename).name+':'+str(location.lineno),
                          'detail':str(exc) if isinstance(exc,(ValueError,FileExistsError,PermissionError)) and 'http' not in str(exc).lower() else 'See sanitized per-sample events; no credentials or authenticated endpoints printed'}),flush=True)
        raise SystemExit(1)
