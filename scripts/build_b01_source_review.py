#!/usr/bin/env python3
"""Package the measured status of B01 140; do not promote partial work to PASS."""
import argparse
import html
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
import cv2
from b01_source_motion import artifact, write_json, ROOT
from retime_epoch_video import retime


def panel(frame, crop):
    x,y,w,h=crop
    selected=frame[y:y+h,x:x+w]
    scale=min(960/w,650/h)
    resized=cv2.resize(selected,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_CUBIC)
    result=np.full((650,960,3),(24,19,16),np.uint8)
    a=(960-resized.shape[1])//2;b=(650-resized.shape[0])//2
    result[b:b+resized.shape[0],a:a+resized.shape[1]]=resized
    return result


def build(base):
    recovery=json.loads((base/'recovery01/recovery.json').read_text())
    fit=json.loads((base/'retarget01/retarget.json').read_text())
    final=json.loads((base/'finalization.json').read_text())
    camera=json.loads(Path(fit['source_camera']['path']).read_text())
    raster=json.loads((base/'isaac_replay01/replay_evidence.json').read_text())
    if final['status']!='PASS_DERIVED_MOTION_VIDEO_USD_AND_KINEMATIC_REPLAY':raise ValueError('Incomplete motion evidence')
    with np.load(base/'retarget01/robot_hands.npz') as z:
        times=z['timestamps_seconds'];affected=z['orientation_query_affected_by_inference'].any(axis=1)
    source=Path(camera['video']['path']);robot=base/'isaac_replay01/replay.mp4'
    movie=base/'comparison_raster.mp4'
    if movie.exists():raise FileExistsError('Preserve existing comparison')
    a,b=cv2.VideoCapture(str(source)),cv2.VideoCapture(str(robot))
    enc=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','bgr24',
        '-s','1920x820','-r','22','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','19',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],stdin=subprocess.PIPE)
    crops={'source':[250,0,700,525],'robot':[260,240,440,240]}
    for i,t in enumerate(times):
        oka,fa=a.read();okb,fb=b.read()
        if not oka or not okb:raise ValueError('Missing comparison frame')
        image=np.full((820,1920,3),(24,19,16),np.uint8)
        image[90:740,:960]=panel(fa,crops['source']);image[90:740,960:]=panel(fb,crops['robot'])
        for text,xy,size,color in [
            ('B01 / 140   Source-timed hand motion review',(28,34),.85,(240,240,240)),
            ('Real C01 camera (crop)',(28,72),.75,(220,220,220)),
            ('Isaac: fitted Sharpa hands (crop; independent viewpoint)',(986,72),.65,(220,220,220)),
            (f'Source frame {45559+i}  |  capture time +{t:.6f} s  |  1x timing',(28,774),.7,(240,240,240)),
            ('Kinematic replay only. Camera calibration, objects, grasp/contact and persona remain unvalidated.',(28,808),.6,(180,200,230))]:
            cv2.putText(image,text,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
        if affected[i]:
            cv2.putText(image,'This frame uses an interpolated ring-finger orientation',(990,774),
                        cv2.FONT_HERSHEY_SIMPLEX,.61,(80,185,255),1,cv2.LINE_AA)
        enc.stdin.write(image.tobytes())
        if i in (20,88,105):cv2.imwrite(str(base/f'comparison_frame_{i}.jpg'),image)
    if a.read()[0] or b.read()[0]:raise ValueError('Extra input frames')
    a.release();b.release();enc.stdin.close()
    if enc.wait()!=0:raise RuntimeError('Comparison encoding failed')
    comparison=retime(movie,base/'retarget01/robot_hands.npz',base/'comparison')
    write_json(base/'comparison/layout.json',{'crops_xywh':crops,'source':artifact(source),'robot':artifact(robot),
               'source_time_mapping':'one-to-one original C01 frame identities, then original epoch PTS',
               'spatial_alignment':False,'captioned_inference_frames':np.flatnonzero(affected).tolist()})
    code=base/'code';code.mkdir(exist_ok=False)
    for filename in ('scripts/b01_source_native_audit.py','scripts/b01_source_motion.py','scripts/b01_source_motion_review.py','scripts/build_b01_source_review.py',
                     'scripts/actionsense_exo_interval.py','tests/test_b01_source_motion.py','tests/test_actionsense_exo_interval.py'):
        p=code/filename;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/filename,p)
    facts={'sample_id':fit['sample_id'],'motion_component':'READY_FOR_REVIEW',
           'full_sample':'IN_PROGRESS','task_result_unchanged':'PASS_AUTHORED_FIXTURE_ONLY',
           'source_task_success':'NOT_EVALUATED','source_persona':'NOT_VALIDATED',
           'original_sensor_sha256':recovery['original']['sha256'],
           'original_unchanged':artifact(recovery['original']['path'])==recovery['original'],
           'interpolated_native_orientations':recovery['original_nonunit_count'],
           'heldout_count':sum(h['count'] for h in recovery['holdout']),
           'heldout_max_deg':max(h['max_deg'] for h in recovery['holdout']),
           'source_frames':len(times),'inference_affected_frames':np.flatnonzero(affected).tolist(),
           'retarget_max_direction_deg':{s:h['final_direction_check']['all_errors']['max_deg'] for s,h in fit['hands'].items()},
           'isaac_max_state_errors':raster['maximum_state_errors'],
           'maximum_pts_error_ns':final['maximum_pts_error_ns'],
           'camera_calibration':'NOT_ESTABLISHED','contact':'NOT_EVALUATED_COLLISIONS_DISABLED',
           'comparison':comparison['video'],
           'next_physical_scene_work':['Recover board, knife and pan geometry/poses in the sensor world.',
                                      'Validate left-hand board grasp and right-hand knife grasp, moving-board contact and source timing.',
                                      'Run new autonomous Astra episode only after that source-specific scene and its controls pass.'],
           'acceptance_dependency':'Team review of explicitly interpolated observations; no original sample marked accepted.'}
    write_json(base/'review_status.json',facts)
    readme=f'''# B01 140: source-motion review

**Motion component: READY FOR REVIEW. Full sample: IN_PROGRESS.**

This run traced the released sensor defect, created a labelled interpolation derivative,
retargeted both hands and verified an Isaac kinematic replay. It does not complete
source-scene, grasp/contact, autonomous source-task or source-persona acceptance.

- [Open review viewer](index.html)
- [Source and fitted robot hands, side by side](comparison/capture_clock.mp4)
- [Full source camera with actual capture timing](source_video/capture_clock.mp4)
- [Full robot replay with actual capture timing](robot_video/capture_clock.mp4)
- [Machine-readable status](review_status.json)

## Evidence

| Check | Result |
| --- | --- |
| Original source comparison | Native positions, orientations and timestamps exactly match a fresh bounded read of the official HDF5 recording |
| Original observations | Unchanged; SHA-256 `{facts['original_sensor_sha256']}` |
| Defect | Six right-ring-finger orientations at native array rows 54 and 286 |
| Derived correction | Shortest-path SLERP between immediate valid neighbors; original valid values, positions and clocks unchanged |
| Withheld-sample check | {facts['heldout_count']} orientations; maximum error {facts['heldout_max_deg']:.6f} degrees; all frozen gates pass |
| Camera-bound robot samples | 176 exact C01 frame epochs; local frames 20 and 105 depend on the six inferred values |
| Final robot direction error | Left {facts['retarget_max_direction_deg']['left']:.4f} degrees maximum; right {facts['retarget_max_direction_deg']['right']:.4f} degrees maximum |
| Joint limits and continuity | Original URDF limits and existing 15-degree palm / 8-degree finger step gates pass |
| Isaac replay | All 176 frames and 46 articulated links per frame checked; maximum position discrepancy {facts['isaac_max_state_errors']['position_m']:.9g} m |
| Video timing | Actual source epochs; maximum timestamp rounding error {facts['maximum_pts_error_ns']} ns; decoded pixels preserved by retiming |
| USD animation | Every source epoch and all 66 hand links checked; held interpolation; original sensor-world scale preserved |
| Physical interaction | Not evaluated; replay uses gravity/collision-disabled kinematic actors |

The opposite signs of neighboring valid quaternions are consistent with sign-unsafe
interpolation upstream, but the upstream processing cause has not been established.
The six estimates are **not restored measurements**. Holdout errors measure consistency
on nearby valid samples, not accuracy against unknown ground truth at the bad samples.
The comparison matches capture time, not camera viewpoint or calibrated image projection.

## Scene review and remaining acceptance

The real person holds the board over a pan and sweeps slices with a knife. The existing
authored adapter instead has a fixed board, a tray and a mounted Cartesian blade. That
adapter remains useful task evidence, but it cannot validate this recovered two-hand
motion or source contact. The present delivery has no recovered board/knife/pan geometry,
their sensor-world poses, or validated grasp transforms. The C01 view crops the head and
part of the interaction; the ego view supplies a better object view but no calibrated
camera-to-Xsens transform. [Ego contact sheet](source_contact_sheet.jpg) and
[C01 contact sheet](C01_contact_sheet.jpg) document the visual review.

Next: recover and validate those object/grasp transforms, build a moving-board scene,
and run physical positive/negative controls before a fresh Astra evaluation. The recovered
reference trajectory must remain separate from evaluated policy inputs. Existing 48
authored-task passes were not rerun or relabelled. Source persona remains NOT VALIDATED.

Review decision: whether these six explicitly marked short interpolations satisfy the
team's source-motion contract. No review approval is inferred from the numerical gates.

## Reproducibility and failures retained

Recovery: `recovery01/recovery.json`; remote comparison: `remote_source_audit.json`;
camera acquisition: `camera03/camera.json`; fit: `retarget01/retarget.json`;
Isaac: `isaac_replay01/replay_evidence.json`; timing/USD: `finalization.json`.
The source-clock animation is `source_clock_animation.usda` and references local converted
assets. The compact review ZIP is for media/code review, not a portable Isaac installation.

Code snapshots are under `code/`. Host Isaac Sim: 6.0.0.1. CPU hand fitting uses the
existing `b01-v2d-retarget:local` image (Pinocchio 3.7.0, NumPy 2.2.6, SciPy 1.17.1).
Recovery/render preparation uses the existing Isaac Python (NumPy 2.3.1, SciPy 1.17.0).
No MANO, WiLoR, SAM3D or new Astra inference was invoked for this native-sensor component.

Twelve focused tests pass (`tests.log`). An exploratory run of the older native-camera
test module had three fixture failures because the host SciPy rejects its old one-axis
Euler array form; those tests were not altered. The unchanged resampling gate was also
tested directly: original input fails and the explicit derivative passes.

Camera attempts 01 and 02 retain HTTP500 failures. Attempt 03 uses bounded upstream
byte ranges and passes all transport, identity, frame count and full-decode checks.
The first replay preparation rejected the 1.50032 ms deviation from nominal 22 fps;
the unchanged CFR gate remains failed. The VFR route preserves actual epochs instead.

Source: ActionSense / S02_split2_label016, CC BY-NC-SA 4.0; DelPreto et al.,
ActionSense, NeurIPS 2022 Datasets and Benchmarks. Keep source attribution and access
restrictions when sharing. Original source paths, exact ranges and hashes are in reports.
'''
    (base/'REVIEW.md').write_text(readme)
    page='''<!doctype html><meta charset="utf-8"><title>B01 140 motion review</title>
<style>body{background:#101827;color:#edf2f7;font:17px system-ui;max-width:1250px;margin:35px auto;padding:0 22px}a{color:#8bc9ff}video{width:100%;background:#000}p{line-height:1.5}.note{background:#283247;padding:16px;border-radius:8px}li{margin:8px 0}</style>
<h1>B01 140 — source-motion review</h1>
<p class="note"><b>Motion component ready for review; full sample remains in progress.</b><br>
Six source orientations are explicitly interpolated. This is a kinematic hand replay;
source scene, grasp/contact and persona remain unvalidated. Views share capture times,
not camera calibration.</p>
<video controls preload="metadata" poster="comparison_frame_88.jpg" src="comparison/capture_clock.mp4"></video>
<p>176 frames. The six inferred source values affect local video frames 20 and 105.
Original observations are unchanged. Source and robot panels are cropped for inspection.</p>
<ul><li><a href="REVIEW.md">Detailed collaborator review</a></li>
<li><a href="source_video/capture_clock.mp4">Full real C01 camera</a> · <a href="robot_video/capture_clock.mp4">Full robot replay</a></li>
<li><a href="review_status.json">Status and metrics</a> · <a href="recovery01/recovery.json">Interpolation and holdouts</a></li>
<li><a href="retarget01/retarget.json">Retarget evidence</a> · <a href="isaac_replay01/replay_evidence.json">Isaac checks</a></li></ul>'''
    (base/'index.html').write_text(page)
    print('Review written:',base/'REVIEW.md',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();build(a.base.resolve())
