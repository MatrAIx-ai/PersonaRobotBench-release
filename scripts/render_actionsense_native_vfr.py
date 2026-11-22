#!/usr/bin/env python3
"""Render one raster per native capture pose; requires separate VFR finalization.

This intermediate renderer preserves source order, not movie presentation times.
Only finalize_actionsense_vfr creates the source-clock accepted MP4/USD evidence.
"""
from unittest.mock import patch
import render_humanoid_motion_only as renderer
from actionsense_native_vfr_humanoid import load_humanoid_tracks

if __name__=='__main__':
    with patch.object(renderer,'load_humanoid_tracks',load_humanoid_tracks):
        raise SystemExit(renderer.main())
