"""Bridge the unchanged native camera controller and measured scorer."""
from scripts.planner_native_manipulation import adapter_namespace
globals().update(adapter_namespace("product_photography"))
