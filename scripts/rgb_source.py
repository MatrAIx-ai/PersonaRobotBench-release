"""Exact released video clocks shared by RGB reconstruction adapters."""
from fractions import Fraction
import math


def timestamp_arrays(times, index):
    result = {'source_frame_index': times['source_frame_index'][index]}
    if 'source_timestamp_ns' in times:
        # Relative presentation time is deliberately not labelled Unix epoch.
        for key in ('source_timestamp_ns', 'source_pts'):
            result[key] = times[key][index]
        for key in ('time_base_numerator', 'time_base_denominator'):
            result[key] = times[key]
    else:
        for key in ('source_epoch_seconds', 'source_nanoseconds'):
            result[key] = times[key][index]
    return result


def timestamp_row(times, index):
    return {key: int(value) for key, value in timestamp_arrays(times, index).items()
            if key != 'source_frame_index'}


def timestamp_ns(prediction):
    if 'source_timestamp_ns' in prediction:
        return int(prediction['source_timestamp_ns'])
    return int(prediction['source_epoch_seconds']) * 1_000_000_000 + int(prediction['source_nanoseconds'])


def frame_timestamps(prediction):
    import numpy as np
    keys = ('source_frame_index', 'source_timestamp_ns', 'source_pts',
            'time_base_numerator', 'time_base_denominator',
            'source_epoch_seconds', 'source_nanoseconds')
    return {key: np.asarray(prediction[key]) for key in keys if key in prediction}


def fixed_rate_timing(timestamps_seconds, nominal_rate, time_base):
    """Accept a CFR grid only within original video-clock quantization.

    Container PTS can alternate integer ticks for a rational nominal FPS.
    Positions/poses remain one-to-one with original frames, without interpolation.
    A true variable-rate trajectory outside one original tick is rejected.
    """
    rate, tick = Fraction(nominal_rate), Fraction(time_base)
    times = [float(value) for value in timestamps_seconds]
    if rate <= 0 or tick <= 0 or len(times) < 2 or not all(map(math.isfinite, times)):
        raise ValueError('Invalid nominal FPS, original time base or source timestamps')
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Non-increasing source presentation times')
    maximum = max(abs(t - times[0] - float(Fraction(i) / rate)) for i, t in enumerate(times))
    tolerance = float(tick) + 1e-9  # integer-nanosecond storage rounding
    if maximum > tolerance:
        raise ValueError('Variable-rate source exceeds original PTS quantization; explicit resampling required')
    return float(rate), {'nominal_fps_rational': str(rate), 'original_time_base': str(tick),
                         'maximum_source_to_nominal_grid_error_s': maximum,
                         'permitted_original_clock_quantization_s': tolerance,
                         'pose_interpolation': False,
                         'policy': 'One original source frame per nominal CFR output frame; deviations limited to one released PTS clock tick plus nanosecond storage rounding. Original PTS and time base remain in source artifacts.'}
