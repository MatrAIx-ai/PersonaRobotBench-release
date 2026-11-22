"""Bounded, CPU-only SfM feasibility gate for existing real-human pilot clips.

The masks and camera initialization are benchmark preprocessing, not released
annotations or measured calibration. No metric scale, motion alignment, or
complete-room reconstruction is claimed. Only the two visually audited inputs
are supported; failed attempts are retained and never replaced with fake poses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = {
    "actionsense": {"sample_id": "S03_split2_label074", "keep_roi_fraction": [0.015, 0.02, 0.40, 0.39]},
    "epic_kitchens": {"sample_id": "P30_07_105", "keep_roi_fraction": [0.015, 0.02, 0.40, 0.42]},
}
THRESHOLDS = {
    "registered_fraction_min": 0.70,
    "registered_temporal_span_fraction_min": 0.75,
    "points_min": 100,
    "mean_reprojection_error_px_max": 2.0,
    "point_error_p95_px_max": 4.0,
    "median_max_track_triangulation_angle_deg_min": 2.0,
    "camera_diameter_over_median_point_depth_min": 0.03,
    "point_cloud_smallest_over_middle_singular_value_min": 0.01,
}
# Authored after inspecting every selected frame at 320x180 display resolution.
# Boxes deliberately include margins around arms, gloves and held utensils.
# These are preprocessing annotations, not dataset-provided foreground masks.
ACTION_SENSE_EXCLUDE_BOXES_320 = {
    0:[160,20,320,180],5:[157,8,320,180],10:[145,0,320,180],15:[135,14,320,180],
    20:[125,38,320,180],25:[125,35,320,180],30:[125,30,320,180],35:[130,25,320,180],
    40:[132,15,320,180],45:[140,14,320,180],50:[147,23,320,180],55:[162,38,320,180],
    61:[165,24,320,180],66:[170,25,320,180],71:[170,20,320,180],76:[198,30,320,180],
    81:[170,50,320,180],86:[177,55,320,180],91:[182,65,320,180],96:[180,62,320,180],
    101:[170,62,320,180],106:[177,62,320,180],111:[175,58,320,180],116:[178,60,320,180],
    121:[195,30,320,180],126:[201,12,320,180],131:[210,0,320,180],136:[215,0,320,180],
    141:[160,0,290,180],146:[64,18,265,180],151:[53,58,245,180],156:[68,66,240,180],
    161:[73,80,255,180],166:[68,78,262,180],171:[70,73,288,180],176:[68,73,280,180],
    182:[62,52,270,180],187:[59,61,262,180],192:[64,54,254,180],197:[64,49,265,180],
    202:[48,60,277,180],207:[49,67,268,180],212:[49,61,265,180],217:[48,64,267,180],
    222:[48,69,281,180],227:[42,56,275,180],232:[44,54,276,180],237:[39,51,280,180],
}


def frame_mask(recipe, width, height, frame_index, bounds):
    import numpy as np

    mask = np.zeros((height, width), np.uint8)
    if recipe == 'fixed_roi':
        x0,y0,x1,y1=bounds;mask[y0:y1,x0:x1]=255
        return mask, {'keep_roi_xyxy_pixels':bounds}
    if frame_index not in ACTION_SENSE_EXCLUDE_BOXES_320:
        raise ValueError('Adaptive mask recipe applies only to its 48 visually inspected source frames')
    mask[4:height-4,4:width-4]=255
    boxes=[ACTION_SENSE_EXCLUDE_BOXES_320[frame_index]]
    if frame_index==136:boxes.append([0,130,125,180])
    if frame_index==141:boxes.append([35,104,165,180])
    # The bottom image boundary can contain body/clothing outside hand boxes.
    boxes.append([0,164,320,180])
    pixels=[]
    for box_index, box in enumerate(boxes):
        # The initial all-frame review found thin utensil tips near several
        # box boundaries; expand all object boxes by 20 display pixels.
        if box_index < len(boxes)-1:
            box=[max(0,box[0]-20),max(0,box[1]-20),min(320,box[2]+20),min(180,box[3]+20)]
        b=[round(v*(width/320 if i%2==0 else height/180)) for i,v in enumerate(box)]
        x0,y0,x1,y1=b;mask[y0:y1,x0:x1]=0;pixels.append(b)
    return mask, {'exclude_boxes_xyxy_pixels':pixels,'foreground_margin_at_320x180_px':20}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prepare(args):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    cfg = CANDIDATES[args.dataset]
    manifest = ROOT / "manifests" / f"{args.dataset}.json"
    samples = json.loads(manifest.read_text())["samples"]
    sample = next(s for s in samples if s["sample_id"] == cfg["sample_id"])
    video = ROOT / sample["files"]["video"]
    if args.output.exists():
        raise ValueError("Use a fresh output directory for preparation")
    args.output.mkdir(parents=True)
    images, masks = args.output / "images", args.output / "masks"
    images.mkdir(); masks.mkdir()
    cv2.setNumThreads(args.threads)
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(video),
    ]))
    pts = [float(f["best_effort_timestamp_time"]) for f in probe["frames"]]
    indices = np.unique(np.rint(np.linspace(0, len(pts) - 1, args.frames)).astype(int))
    cap = cv2.VideoCapture(str(video))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    bounds = [round(v * (width if i % 2 == 0 else height)) for i, v in enumerate(cfg["keep_roi_fraction"])]
    x0, y0, x1, y1 = bounds
    rows = []; tiles = []
    sheet_indices = set(np.rint(np.linspace(0, len(indices) - 1, 12)).astype(int))
    for ordinal, index in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)); ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot decode source frame {index}")
        mask, definition = frame_mask(args.mask_recipe,width,height,int(index),bounds)
        name = f"frame_{index:06d}.png"
        if not cv2.imwrite(str(images / name), frame) or not cv2.imwrite(str(masks / (name + ".png")), mask):
            raise RuntimeError("Cannot save frame/mask")
        rows.append({"image_name": name, "source_frame_index": int(index), "local_pts_seconds": pts[index],
                     "image_sha256": digest(images / name), "mask_sha256": digest(masks / (name + ".png")),
                     "mask_definition": definition, "mask_valid_fraction":float((mask>0).mean())})
        if ordinal in sheet_indices:
            preview = frame.copy(); preview[mask == 0] = (preview[mask == 0] * 0.18).astype(np.uint8)
            if args.mask_recipe=='fixed_roi':
                cv2.rectangle(preview, (x0,y0), (x1-1,y1-1), (0,255,0), 2)
            tile = Image.new("RGB", (320, 204), "white")
            tile.paste(Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)).resize((320,180)), (0,0))
            ImageDraw.Draw(tile).text((5,185), f"frame {index} / {pts[index]:.3f}s", fill="black")
            tiles.append(tile)
    cap.release()
    sheet = Image.new("RGB", (1280, 204 * math.ceil(len(tiles)/4)), "white")
    for i,tile in enumerate(tiles): sheet.paste(tile, ((i%4)*320,(i//4)*204))
    sheet.save(args.output / "mask_contact_sheet.png")
    provenance = sample.get("provenance", {})
    evidence = {
        "dataset": args.dataset, "sample_id": sample["sample_id"], "user_id": sample["user_id"],
        "semantic_action": sample["action"], "source_video_id": sample["source_video_id"],
        "source_license": sample.get("license"),
        "source_video": str(video), "source_sha256": digest(video),
        "manifest": str(manifest), "manifest_sha256": digest(manifest),
        "source_interval_seconds": [provenance.get("source_start_time", sample.get("start_time")),
                                    provenance.get("source_end_time", sample.get("end_time"))],
        "local_video_pts_seconds": [pts[0],pts[-1]], "decoded_source_frame_count": len(pts),
        "image_size": [width,height], "frames": rows,
        "mask": {"origin": "benchmark_authored_preprocessing_not_dataset_annotation",
                 "method": args.mask_recipe,
                 "definition": "Fixed retained ROI" if args.mask_recipe=='fixed_roi' else "Manually authored per-frame conservative exclusion boxes for gloves, arms, held cutlery, and body at lower edge; original frames retained",
                 "keep_roi_xyxy_pixels": bounds if args.mask_recipe=='fixed_roi' else None,
                 "valid_fraction": float(np.mean([r['mask_valid_fraction'] for r in rows])),
                 "scope": "Observed static background only; not semantic ground truth or a complete foreground segmentation",
                 "visual_review": "PENDING", "contact_sheet": str(args.output / "mask_contact_sheet.png")},
        "camera_calibration": "UNAVAILABLE; SIMPLE_RADIAL single shared camera initialized from image dimensions and refined by SfM",
        "metric_scale": "UNOBSERVED", "human_motion_camera_alignment": "NOT_ESTABLISHED",
        "source_data_modified": False,
    }
    save(args.output / "input_provenance.json", evidence)
    print(json.dumps({"prepared": args.dataset, "frames":len(rows), "output":str(args.output)}), flush=True)


def summarize_reconstruction(rec, provenance):
    import numpy as np

    ids = list(rec.reg_image_ids())
    centers = {i: np.asarray(rec.images[i].projection_center()) for i in ids}
    xyz = np.array([p.xyz for p in rec.points3D.values()])
    errors = np.array([p.error for p in rec.points3D.values()])
    angles, depths = [], []
    for point in rec.points3D.values():
        cs = [centers[e.image_id] for e in point.track.elements if e.image_id in centers]
        if len(cs)<2: continue
        rays = np.asarray([point.xyz-c for c in cs]); dist = np.linalg.norm(rays,axis=1)
        if np.any(dist <= 1e-10): continue
        directions = rays/dist[:,None]
        theta = np.degrees(np.arccos(np.clip(directions @ directions.T,-1,1)))
        angles.append(float(theta.max())); depths.extend(dist.tolist())
    cs = np.array(list(centers.values()))
    diameter = float(np.linalg.norm(cs[:,None]-cs[None,:],axis=2).max()) if len(cs)>1 else 0.0
    median_depth = float(np.median(depths)) if depths else None
    singular = np.linalg.svd(xyz - np.median(xyz,axis=0),compute_uv=False) if len(xyz)>2 else []
    by_name={f['image_name']:f for f in provenance['frames']}
    registered=[{'image_id':i,'image_name':rec.images[i].name,'camera_center_arbitrary_units':centers[i].tolist(),
                 'source_frame_index':by_name[rec.images[i].name]['source_frame_index'],
                 'local_pts_seconds':by_name[rec.images[i].name]['local_pts_seconds']} for i in ids]
    times=[r['local_pts_seconds'] for r in registered]; span=provenance['local_video_pts_seconds']
    result={
        'registered_images':len(ids), 'selected_images':len(provenance['frames']),
        'registered_fraction':len(ids)/len(provenance['frames']),
        'registered_temporal_span_fraction':(max(times)-min(times))/(span[1]-span[0]) if len(times)>1 else 0.0,
        'points3D':len(xyz), 'mean_reprojection_error_px':float(rec.compute_mean_reprojection_error()) if len(xyz) else None,
        'point_error_p95_px':float(np.percentile(errors,95)) if len(errors) else None,
        'median_max_track_triangulation_angle_deg':float(np.median(angles)) if angles else None,
        'triangulation_angle_p10_deg':float(np.percentile(angles,10)) if angles else None,
        'camera_diameter_arbitrary_units':diameter,'median_point_depth_arbitrary_units':median_depth,
        'camera_diameter_over_median_point_depth':diameter/median_depth if median_depth else None,
        'point_cloud_singular_values':list(map(float,singular)),
        'point_cloud_smallest_over_middle_singular_value':float(singular[-1]/singular[-2]) if len(singular)==3 and singular[-2]>1e-12 else None,
        'registered_image_evidence':registered,
        'cameras':[{'id':cid,'model':c.model_name,'width':c.width,'height':c.height,'estimated_parameters':c.params.tolist()} for cid,c in rec.cameras.items()],
    }
    checks={
        'registration_coverage':result['registered_fraction']>=THRESHOLDS['registered_fraction_min'],
        'temporal_coverage':result['registered_temporal_span_fraction']>=THRESHOLDS['registered_temporal_span_fraction_min'],
        'points':len(xyz)>=THRESHOLDS['points_min'],
        'reprojection':result['mean_reprojection_error_px'] is not None and result['mean_reprojection_error_px']<=THRESHOLDS['mean_reprojection_error_px_max'],
        'reprojection_p95':result['point_error_p95_px'] is not None and result['point_error_p95_px']<=THRESHOLDS['point_error_p95_px_max'],
        'triangulation':result['median_max_track_triangulation_angle_deg'] is not None and result['median_max_track_triangulation_angle_deg']>=THRESHOLDS['median_max_track_triangulation_angle_deg_min'],
        'baseline':result['camera_diameter_over_median_point_depth'] is not None and result['camera_diameter_over_median_point_depth']>=THRESHOLDS['camera_diameter_over_median_point_depth_min'],
        'nonplanarity':result['point_cloud_smallest_over_middle_singular_value'] is not None and result['point_cloud_smallest_over_middle_singular_value']>=THRESHOLDS['point_cloud_smallest_over_middle_singular_value_min'],
    }
    return result,checks


def run_sfm(args):
    import pycolmap

    provenance=json.loads((args.output/'input_provenance.json').read_text())
    if provenance['dataset']!=args.dataset or provenance['source_sha256']!=digest(provenance['source_video']):
        raise ValueError('Dataset/source provenance mismatch')
    if provenance['mask']['visual_review']!='PASS_STATIC_BACKGROUND_ONLY':
        raise ValueError('Review the actual mask contact sheet before running SfM; no automatic approval')
    for f in provenance['frames']:
        if digest(args.output/'images'/f['image_name'])!=f['image_sha256'] or digest(args.output/'masks'/(f['image_name']+'.png'))!=f['mask_sha256']:
            raise ValueError('Prepared image/mask hash mismatch')
    db=args.output/'database.db'
    if db.exists(): raise ValueError('Refusing to overwrite or resume an existing SfM attempt')
    report={'status':'RUNNING','dataset':args.dataset,'sample_id':provenance['sample_id'],'user_id':provenance['user_id'],
            'source_video_id':provenance['source_video_id'],'input_provenance_sha256':digest(args.output/'input_provenance.json'),
            'pycolmap_version':pycolmap.__version__,'device':'CPU','threads':args.threads,'thresholds':THRESHOLDS,
            'gate_scope':'Camera/point feasibility only; not validated environment reconstruction, physical geometry, or task success',
            'metric_scale':'UNOBSERVED','human_motion_camera_alignment':'NOT_ESTABLISHED','models':[]}
    snapshot = args.output / 'runner_snapshot.py'
    snapshot.write_bytes(Path(__file__).read_bytes())
    report['runner_snapshot_sha256'] = digest(snapshot)
    started=time.monotonic()
    try:
        reader=pycolmap.ImageReaderOptions();reader.camera_model='SIMPLE_RADIAL';reader.mask_path=str(args.output/'masks')
        extraction=pycolmap.FeatureExtractionOptions();extraction.num_threads=args.threads;extraction.use_gpu=False;extraction.sift.max_num_features=4096
        matching=pycolmap.FeatureMatchingOptions();matching.num_threads=args.threads;matching.use_gpu=False
        verification=pycolmap.TwoViewGeometryOptions();verification.ransac.random_seed=0;verification.ransac.num_threads=1
        mapping=pycolmap.IncrementalPipelineOptions();mapping.num_threads=args.threads;mapping.mapper.num_threads=args.threads
        mapping.random_seed=0;mapping.mapper.random_seed=0;mapping.triangulation.random_seed=0
        mapping.multiple_models=True;mapping.max_num_models=3;mapping.min_model_size=8;mapping.init_num_trials=60
        mapping.structure_less_registration_fallback=False;mapping.structure_less_registration_only=False
        mapping.max_runtime_seconds=180;mapping.ba_use_gpu=False;mapping.ba_local_max_num_iterations=30;mapping.ba_global_max_num_iterations=50
        mapping.mapper.init_min_num_inliers=50;mapping.mapper.init_min_tri_angle=4.0
        mapping.mapper.abs_pose_min_num_inliers=30;mapping.mapper.filter_min_tri_angle=1.5
        report['options']={'reader':reader.todict(),'extraction':extraction.todict(),'matching':matching.todict(),
                           'verification':verification.todict(),'mapping':mapping.todict()}
        # Pybind enums/sets in option records are rendered without changing options.
        report['options']={k:json.loads(json.dumps(v,default=lambda v:sorted(v) if isinstance(v,set) else str(v))) for k,v in report['options'].items()}
        pycolmap.extract_features(db,args.output/'images',camera_mode=pycolmap.CameraMode.SINGLE,reader_options=reader,extraction_options=extraction,device=pycolmap.Device.cpu)
        report['feature_extraction_wall_seconds']=time.monotonic()-started
        pycolmap.match_exhaustive(db,matching_options=matching,verification_options=verification,device=pycolmap.Device.cpu)
        with sqlite3.connect(db) as conn:
            report['keypoints_per_image']=[{'image_id':int(i),'keypoints':int(n)} for i,n in conn.execute('SELECT image_id,rows FROM keypoints')]
            report['verified_pair_configuration_counts']=[{'configuration':int(c),'configuration_name':pycolmap.TwoViewGeometryConfiguration(c).name,
                                                          'pairs':int(n),'summed_inlier_matches':int(k or 0)}
                                                         for c,n,k in conn.execute('SELECT config,count(*),sum(rows) FROM two_view_geometries GROUP BY config')]
        output=args.output/'sparse';output.mkdir()
        reconstructions=pycolmap.incremental_mapping(db,args.output/'images',output,options=mapping)
        for model_id,rec in reconstructions.items():
            summary,checks=summarize_reconstruction(rec,provenance)
            rec.write_text(output/str(model_id))
            report['models'].append({'model_id':int(model_id),'summary':summary,'gate_checks':checks,'gate_pass':all(checks.values())})
        accepted=[m for m in report['models'] if m['gate_pass']]
        report['status']='PASS_FEASIBILITY_ONLY' if accepted else 'FAIL_FEASIBILITY_GATE'
        report['selected_model_id']=max(accepted,key=lambda m:m['summary']['registered_images'])['model_id'] if accepted else None
        report['failure_reason']=None if accepted else ('No reconstruction registered under the bounded CPU settings' if not report['models'] else 'No model met all predeclared coverage/reprojection/parallax/baseline/nonplanarity checks')
    except Exception as exc:
        report.update(status='ERROR',error=str(exc),traceback=traceback.format_exc())
    report['wall_seconds']=time.monotonic()-started
    save(args.output/'sfm_gate.json',report)
    print(json.dumps({k:report[k] for k in ['status','dataset','sample_id','wall_seconds']},indent=2),flush=True)
    return report['status']!='ERROR'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=sorted(CANDIDATES));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stage',choices=['prepare','sfm'],required=True);p.add_argument('--frames',type=int,default=48)
    p.add_argument('--mask-recipe',choices=['fixed_roi','actionsense_adaptive_boxes'],default='fixed_roi')
    p.add_argument('--threads',type=int,default=6);args=p.parse_args()
    if not 8<=args.frames<=48 or not 1<=args.threads<=6:p.error('Require 8–48 frames and 1–6 CPU threads')
    if args.mask_recipe=='actionsense_adaptive_boxes' and (args.dataset!='actionsense' or args.frames!=48):
        p.error('Adaptive recipe applies only to the 48 reviewed ActionSense frames')
    # Set limits before importing NumPy/OpenCV/COLMAP in the selected stage.
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(args.threads)
    args.output=args.output.resolve()
    if args.stage=='prepare':prepare(args)
    else:raise SystemExit(0 if run_sfm(args) else 1)


if __name__=='__main__':main()
