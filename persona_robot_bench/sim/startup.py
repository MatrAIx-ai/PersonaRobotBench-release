"""Acquire Kit's core interfaces serially before constructing SimulationApp.

Import this module freely outside Isaac; native imports occur only in the
explicit startup call. It loads dictionary before settings on the main thread,
holds both interfaces and writes no settings or scene/physics state.
"""
import os
from pathlib import Path
import threading

_HELD_INTERFACES = ()


def preacquire_core_interfaces():
    """Run after importing isaacsim, before SimulationApp starts Kit workers.

    This matches the measured Isaac Sim 6.0 startup-order workaround. Keep strong
    references for the application's lifetime; never change the experience or its
    settings to work around a failed initialization.
    """
    global _HELD_INTERFACES
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Isaac core interfaces must be acquired on the main thread")
    app_path = os.environ.get("CARB_APP_PATH")
    if not app_path:
        raise RuntimeError("CARB_APP_PATH is required; use the configured Isaac Python launcher")
    import carb
    import carb.dictionary
    import carb.settings
    framework = carb.get_framework()
    plugins = str(Path(app_path) / "kernel/plugins")
    framework.load_plugins(loaded_file_wildcards=["carb.dictionary.plugin"], search_paths=[plugins])
    dictionary = carb.dictionary.get_dictionary()
    if dictionary is None:
        raise RuntimeError("Dictionary interface preacquisition failed")
    framework.load_plugins(loaded_file_wildcards=["carb.settings.plugin"], search_paths=[plugins])
    settings = carb.settings.get_settings()
    if settings is None:
        raise RuntimeError("Settings interface preacquisition failed")
    _HELD_INTERFACES = (dictionary, settings)
    return _HELD_INTERFACES
