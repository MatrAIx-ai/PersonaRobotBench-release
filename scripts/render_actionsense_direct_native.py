#!/usr/bin/env python3
"""Neutral direct-native replay using process-local strict loader dispatch."""
from unittest.mock import patch
import render_humanoid_motion_only as renderer
from actionsense_direct_native_humanoid import load_humanoid_tracks

if __name__ == '__main__':
    with patch.object(renderer, 'load_humanoid_tracks', load_humanoid_tracks):
        renderer.main()
