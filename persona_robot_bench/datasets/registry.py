from importlib import import_module

ADAPTERS = {
    "gait3d": "Gait3DDataset", "actionsense": "ActionSenseDataset",
    "egoexo4d": "EgoExo4DDataset", "autsl": "AUTSLDataset", "grab": "GRABDataset",
    "arctic": "ARCTICDataset", "epic_kitchens": "EPICKitchensDataset",
    "ntu120": "NTU120Dataset", "wlasl": "WLASLDataset",
}


def get_dataset(name, manifest=None, root="."):
    if name not in ADAPTERS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {', '.join(ADAPTERS)}")
    adapter = getattr(import_module(f"persona_robot_bench.datasets.{name}"), ADAPTERS[name])
    return adapter(manifest or f"manifests/{name}.json", root=root)
