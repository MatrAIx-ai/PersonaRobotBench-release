#!/usr/bin/env python3
"""Reproduce B01 140's bounded comparison against the released sensor archive.

Run with a Python environment containing numpy, h5py and requests. No SciPy,
simulator, model weights, or full-session download is required.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from actionsense_hand_sensor import RangeReader

ROOT=Path(__file__).resolve().parents[1]
SAMPLE='S02_split2_label016'


def audit(out):
    out=Path(out).resolve()
    if out.exists():raise FileExistsError('Use a fresh source audit directory')
    base=ROOT/'data/pilot/actionsense/native100'/SAMPLE/'attempt01'
    evidence=json.loads((base/'extraction.json').read_text())
    source=base/'native_hand_body.npz'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if digest!=evidence['output']['sha256']:raise ValueError('Original extraction hash differs')
    out.mkdir(parents=True)
    result={'sample_id':SAMPLE,'created_utc':datetime.now(timezone.utc).isoformat(),
            'source_url':evidence['source_url'],'source_npz_sha256':digest,'streams':{}}
    try:
        with np.load(source,allow_pickle=False) as local:
            with RangeReader(evidence['source_url'],max_bytes=32*1024**2) as remote:
                with h5py.File(remote,'r') as h:
                    arrays={}
                    for key in ('segment_orientations_wxyz','segment_positions_cm'):
                        lo,hi=evidence['streams'][key]['source_rows_half_open']
                        group=h[evidence['streams'][key]['hdf5_group']]
                        values=group['data'][lo:hi];clock=group['time_s'][lo:hi].reshape(-1)
                        arrays[key]=values;arrays[key+'_epoch_s']=clock
                        result['streams'][key]={'rows':[lo,hi],
                            'exact_values_match':bool(np.array_equal(values,local[key])),
                            'max_abs_error':float(np.max(abs(values-local[key]))),
                            'exact_timestamps_match':bool(np.array_equal(clock,local[key+'_epoch_s']))}
                    np.savez_compressed(out/'remote_native_values.npz',**arrays)
                result['http']={'size_bytes':remote.size,'received_bytes':remote.transferred,
                                'validators':remote.validators,'requests':remote.requests}
        result['status']='REMOTE_SOURCE_COMPARED'
    except Exception as exc:
        result.update(status='REMOTE_SOURCE_FETCH_FAILED',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:(out/'remote_source_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'streams':result['streams']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    audit(p.parse_args().out)
