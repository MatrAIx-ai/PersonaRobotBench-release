"""Explicit bounds for the initial pilot and the authorized 100-sample expansion."""


def manifest_sample_limit(manifest):
    limit = manifest.get("sample_limit", 10)
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("sample_limit must be an integer between 1 and 100")
    if limit > 10 and manifest.get("pilot_phase") != "expanded_100":
        raise ValueError("More than 10 samples requires pilot_phase=expanded_100")
    return limit
