"""Measured anatomical body-frame adapters for private persona calibration.

These are coordinate/measurement adapters, not a personality classifier.
Reference height must be measured independently of the scored motion. Derived
sampling never changes the released arrays, capture timing or replay speed.
"""
import numpy as np

from .v2d_criteria import BODY_FRAME, BODY_UNITS


PROTOCOL = 'anatomical_frame_linear_30hz_v1'
LANDMARKS = ('left_hip', 'right_hip', 'left_shoulder', 'right_shoulder',
             'left_wrist', 'right_wrist')


def anatomical_coordinates(points, reference_height_m):
    """Rightward x, hip-to-shoulder y, right-handed z; hip midpoint origin.

    Derive each frame from actual landmarks rather than assuming the source's
    world axes or root-link orientation are an anatomical coordinate frame.
    """
    if not np.isfinite(reference_height_m) or reference_height_m <= 0:
        raise ValueError('Positive independently measured reference height required')
    arrays = {key: np.asarray(points[key], dtype=float) for key in LANDMARKS}
    n = len(arrays['left_hip'])
    if n < 2 or any(x.shape != (n, 3) or not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError('At least two fully observed finite landmark frames required')
    origin = (arrays['left_hip'] + arrays['right_hip']) / 2
    shoulders = (arrays['left_shoulder'] + arrays['right_shoulder']) / 2
    x = arrays['right_shoulder'] - arrays['left_shoulder']
    norm = np.linalg.norm(x, axis=1)
    if (norm < 1e-5).any():
        raise ValueError('Degenerate shoulder baseline')
    x /= norm[:, None]
    y = shoulders - origin
    y -= (y*x).sum(axis=1)[:, None] * x
    norm = np.linalg.norm(y, axis=1)
    if (norm < 1e-5).any():
        raise ValueError('Degenerate torso baseline')
    y /= norm[:, None]
    z = np.cross(x, y)
    basis = np.stack([x, y, z], axis=-1)
    return {key: np.einsum('ni,nij->nj', value-origin, basis)/reference_height_m
            for key, value in arrays.items()}, basis, origin


def derived_trace(points, time_s, *, reference_height_m, height_evidence,
                  binding, kind, source_sha256, extractor):
    """Sample a separate derived 30Hz trace without bridging observation gaps.

    Time starts at the first observed state; a final fractional grid interval
    is omitted. All coordinates are transformed before linear interpolation.
    Missing landmarks must be handled by an explicit independently reviewed
    eligibility protocol, not silently filled or concatenated here.
    """
    times = np.asarray(time_s, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or not (np.diff(times) > 0).all()):
        raise ValueError('Strictly increasing finite measured/declared clock required')
    if not height_evidence or kind not in ('released_motion', 'measured_simulator_state'):
        raise ValueError('Measured height provenance and trace kind required')
    local, _, _ = anatomical_coordinates(points, reference_height_m)
    if len(next(iter(local.values()))) != len(times):
        raise ValueError('Landmarks and clock length differ')
    # Gaps >1.5 source intervals are a missing-observation interval, not motion.
    if np.diff(times).max() > 1.5*np.median(np.diff(times)):
        raise ValueError('Nonuniform clock contains gaps; no interpolation across gaps')
    relative = times-times[0]
    grid = np.arange(int(np.floor(relative[-1]*30 + 1e-8))+1)/30
    if len(grid) < 2:
        raise ValueError('Trace does not cover two derived 30Hz observations')
    sampled = {key: np.stack([np.interp(grid, relative, value[:, j])
                             for j in range(3)], axis=1)
               for key, value in local.items()}
    return dict(binding=binding, units=BODY_UNITS, coordinate_frame=BODY_FRAME,
        frames=[dict(time_s=float(t), joints={key: value[i].tolist()
                                             for key, value in sampled.items()})
                for i, t in enumerate(grid)],
        measurement_provenance=dict(kind=kind, source_sha256=source_sha256,
            extractor=extractor, sampling_protocol=PROTOCOL,
            frame_transform=dict(method='per_frame_hip_midpoint_anatomical_orthonormal_v1',
                x_axis='left_to_right_shoulder', y_axis='hip_to_shoulder_orthogonal_to_x',
                z_axis='x_cross_y', reference_height_m=float(reference_height_m),
                height_evidence=height_evidence),
            input_frames=len(times), derived_frames=len(grid),
            input_clock_modified=False,
            timing_note='ARCTIC input uses nominal V2D30Hz row order; not released capture timestamps. Simulator input uses measured clock.',
            interpretation='Measured geometry proxy; not an identity-specific preference or semantic validation.'))
