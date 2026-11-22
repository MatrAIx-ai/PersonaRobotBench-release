"""Bridge the unchanged native breakfast controller and measured scorer."""
from scripts.planner_native_manipulation import adapter_namespace
globals().update(adapter_namespace("breakfast_preparation"))
