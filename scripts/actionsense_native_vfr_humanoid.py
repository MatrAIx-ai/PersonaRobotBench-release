#!/usr/bin/env python3
"""Isolated source-epoch humanoid entry; live CFR/shared implementations stay intact."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch
import actionsense_direct_native_humanoid as direct
import replay_actionsense_direct_native_isaac6 as cfr
from humanoid_source_retarget import artifact,verified
from finalize_actionsense_vfr import load_accepted_tracks

ROUTE='actionsense_native_vfr'


def validate_config(config):
    if (config.get('source_route')!=ROUTE or config.get('wrist_position_gate_m')!=.02
            or config.get('wrist_rotation_gate_rad')!=.2 or config.get('engineering_joint_speed_cap_rad_s')!=6.):
        raise ValueError('Require explicit VFR native source with unchanged fit/speed limits')
    snapshot=verified(config['direct_native_wrapper_snapshot'])
    if snapshot.read_bytes()!=Path(__file__).read_bytes():raise ValueError('Executing VFR wrapper differs from pinned snapshot')
    for ref in config['vfr_wrapper_dependencies']:verified(ref)
    return snapshot


@contextmanager
def dispatch():
    # These module objects belong to this process only. Their files and every
    # concurrent CFR/signing worker remain untouched.
    original_inputs=direct.load_inputs
    def native_inputs(config):
        tracks,world,eligible,inputs=original_inputs(config)
        tracks.metadata['timing_kind']='exact released source capture epochs; variable frame presentation times; nominal22 is only USD time-code scale'
        tracks.metadata['source_timing_note']='Native sensors interpolated once to exact capture epochs; VFR video PTS preserve those instants and the humanoid solver uses actual intervals'
        return tracks,world,eligible,inputs
    with patch.object(direct,'SOURCE_ROUTE',ROUTE),patch.object(direct,'validate_config',validate_config), \
         patch.object(cfr,'load_direct_native_replay',load_accepted_tracks),patch.object(direct,'load_inputs',native_inputs):
        yield


def run(config,output):
    with dispatch():return direct.run(config,output)


def load_humanoid_tracks(path):
    with dispatch():return direct.load_humanoid_tracks(path)


def make_config(accepted,source,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve existing VFR config')
    template=json.loads((direct.ROOT/'outputs/humanoid_source_pilot/wlasl_config.json').read_text())
    config={k:template[k] for k in ('g1_asset_report','g1_converted_usd','velocity_limit_urdf')}
    for ref in config.values():verified(ref)
    output.parent.mkdir(parents=True,exist_ok=True);snapshot=output.with_suffix('.vfr_wrapper_snapshot.py')
    with snapshot.open('xb') as f:f.write(Path(__file__).read_bytes())
    config.update(source_route=ROUTE,accepted_replay=artifact(accepted),direct_native_source=artifact(source),
        direct_native_wrapper_snapshot=artifact(snapshot),engineering_joint_speed_cap_rad_s=6.,
        max_nfev=120,wrist_position_gate_m=.02,wrist_rotation_gate_rad=.2,
        vfr_wrapper_dependencies=[artifact(Path(__file__).with_name(name)) for name in
            ('actionsense_direct_native_humanoid.py','finalize_actionsense_vfr.py','replay_actionsense_native_vfr.py')])
    with output.open('x') as f:json.dump(config,f,indent=2);f.write('\n')
    return config


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--accepted-replay',type=Path);p.add_argument('--native-evidence',type=Path);p.add_argument('--config-output',type=Path)
    a=p.parse_args()
    if a.config:
        if not a.output:p.error('--output required')
        r=run(a.config,a.output);print(json.dumps({'status':r['status'],'frames':r['source_frames'],'gate':r['target_fit_gate']}))
    else:
        if not all((a.accepted_replay,a.native_evidence,a.config_output)):p.error('Source/config output arguments required')
        make_config(a.accepted_replay,a.native_evidence,a.config_output);print(a.config_output)
