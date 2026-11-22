"""Read persona records without deriving robot preferences from human traits.

Supported inputs are MatrAIx ``dimensions`` records, legacy grouped domains,
APB ``attributes`` records, and individual decoded MatrAIx sampler rows. The
``task_preferences`` field is this bridge's explicit extension, not a native
MatrAIx field. A caller must supply any mapping from traits to task preferences.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path
from typing import Any


_DOMAINS = ("demographics", "psychology", "communication", "preferences", "behavior")
_METADATA = (
    "source", "version", "display_name", "name", "summary", "system_prompt", "note",
    "pair_id", "source_row_index", "source_record_id", "grounding",
)
_RESERVED = frozenset((
    "persona_id", "source_format", "dimensions", "attributes", "task_preferences",
    "provenance", "metadata", *_DOMAINS, *_METADATA,
))


def _key(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string")
    return value


def _json_copy(value: Any, path: str) -> Any:
    """Copy JSON-compatible values, rejecting nonfinite numbers and YAML objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must not contain NaN or infinity")
        return value
    if isinstance(value, Mapping):
        return {_key(k, f"{path} key"): _json_copy(v, f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, list):
        return [_json_copy(v, f"{path}[{i}]") for i, v in enumerate(value)]
    raise ValueError(f"{path} must contain only JSON values; got {type(value).__name__}")


def _attribute_value(value: Any, path: str, *, allow_list: bool = False) -> Any:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if allow_list and isinstance(value, list):
        result = []
        for i, item in enumerate(value):
            parsed = _attribute_value(item, f"{path}[{i}]")
            if parsed is not None:
                result.append(parsed)
        return result or None
    if isinstance(value, (str, bool, int, float)):
        return _json_copy(value, path)
    raise ValueError(f"{path} must be a scalar attribute value{' or a list of scalars' if allow_list else ''}")


def _task_preferences(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("task_preferences must map task identifiers to preference records")
    records = {}
    for task_id, record in raw.items():
        # YAML users commonly leave numeric task identifiers unquoted.
        if isinstance(task_id, int) and not isinstance(task_id, bool):
            task_id = str(task_id)
        task_id = _key(task_id, "task_preferences task identifier")
        if task_id in records:
            raise ValueError(f"Duplicate task_preferences identifier after normalization: {task_id}")
        path = f"task_preferences.{task_id}"
        if not isinstance(record, Mapping):
            raise ValueError(f"{path} must be a record containing preferences, preference_text, or history")
        copied = _json_copy(record, path)
        preferences = copied.get("preferences")
        preference_text = copied.get("preference_text")
        history = copied.get("history")
        if preferences is not None and not isinstance(preferences, (dict, str)):
            raise ValueError(f"{path}.preferences must be an object or string")
        if preference_text is not None:
            _key(preference_text, f"{path}.preference_text")
        if isinstance(preferences, str) and not preferences.strip():
            raise ValueError(f"{path}.preferences must not be an empty string")
        if history is not None:
            if not isinstance(history, list):
                raise ValueError(f"{path}.history must be a list of observed_behavior/accepted records")
            for i, event in enumerate(history):
                if not isinstance(event, dict):
                    raise ValueError(f"{path}.history[{i}] must be an object")
                _key(event.get("observed_behavior"), f"{path}.history[{i}].observed_behavior")
                if not isinstance(event.get("accepted"), bool):
                    raise ValueError(f"{path}.history[{i}].accepted must be a boolean")
        if not preferences and not preference_text and not history:
            raise ValueError(f"{path} needs non-empty preferences, preference_text, or history")
        records[task_id] = copied
    return {key: records[key] for key in sorted(records)}


def normalize_profile(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Return a detached, deterministic JSON record for one persona.

    Null/blank attribute values are unknown and omitted, never imputed. Literal
    categorical strings (including ``"No knowledge"``) are preserved. Grouped
    attributes use dotted IDs, e.g. ``psychology.big_five.openness``. Their
    scalar-list values remain lists. ``source_path`` records the original field.
    Optional ``provenance`` is copied verbatim; other source/identity annotations
    are retained in ``metadata``. No physical preference is inferred here.

    A whole benchmark ``{A: ..., B: ...}`` catalog is not a single profile. Select
    a case and put its task-specific content under ``task_preferences[task_id]``.
    """
    if not isinstance(mapping, Mapping):
        raise ValueError("A persona profile must be one JSON/YAML object, not a list or null")
    for key in mapping:
        _key(key, "Profile key")
    persona_id = mapping.get("persona_id")
    if isinstance(persona_id, int) and not isinstance(persona_id, bool):
        persona_id = str(persona_id)
    if persona_id is not None:
        persona_id = _key(persona_id, "persona_id")

    attributes: dict[str, dict[str, Any]] = {}

    def add(attr_id: str, value: Any, path: str, *, details=None, allow_list=False):
        attr_id = _key(attr_id, "Attribute id")
        value = _attribute_value(value, path, allow_list=allow_list)
        if value is None:
            return
        if attr_id in attributes:
            raise ValueError(f"Duplicate attribute id: {attr_id}")
        attribute = {"id": attr_id, "value": value, "source_path": path}
        for field in ("label", "category"):
            if details is not None and details.get(field) is not None:
                attribute[field] = _key(details[field], f"{path}.{field}")
        attributes[attr_id] = attribute

    def flatten(group: Mapping[str, Any], prefix: str):
        for key, value in group.items():
            key = _key(key, f"{prefix} key")
            path = f"{prefix}.{key}"
            if isinstance(value, Mapping):
                flatten(value, path)
            else:
                add(path, value, path, allow_list=True)

    has_dimensions = "dimensions" in mapping
    has_attributes = "attributes" in mapping
    has_domains = any(domain in mapping for domain in _DOMAINS)
    if has_dimensions and has_attributes:
        raise ValueError("Use either dimensions or attributes in one profile, not both")
    if "preference_text" in mapping and not (has_dimensions or has_attributes or "task_preferences" in mapping):
        raise ValueError("A benchmark case needs a task identifier; wrap it under task_preferences[task_id]")

    if has_dimensions:
        dims = mapping["dimensions"]
        if not isinstance(dims, Mapping):
            raise ValueError("dimensions must be an object; use null for unknown individual values")
        for attr_id, value in dims.items():
            add(attr_id, value, f"dimensions.{attr_id}")
        source_format = "matraix_dimensions"
    elif has_attributes:
        attrs = mapping["attributes"]
        if isinstance(attrs, Mapping):
            for attr_id, record in attrs.items():
                if record is None:
                    continue
                if not isinstance(record, Mapping) or "value" not in record:
                    raise ValueError(f"attributes.{attr_id} must be an object containing value")
                add(attr_id, record["value"], f"attributes.{attr_id}.value", details=record)
            source_format = "apb_attributes"
        elif isinstance(attrs, list):
            # Allow saved normalized bridge records to be loaded again.
            for i, record in enumerate(attrs):
                if not isinstance(record, Mapping) or "id" not in record or "value" not in record:
                    raise ValueError(f"attributes[{i}] must contain id and value")
                path = _key(record.get("source_path", f"attributes[{i}].value"), "source_path")
                add(record["id"], record["value"], path, details=record, allow_list=True)
            source_format = _key(mapping.get("source_format", "persona_bridge"), "source_format")
        else:
            raise ValueError("attributes must be an APB object or a normalized attribute list")
    elif has_domains:
        source_format = "matraix_grouped"
    elif not any(k not in _RESERVED for k in mapping):
        source_format = "persona_bridge"
    else:
        source_format = "matraix_sampler"
        for attr_id, value in mapping.items():
            if attr_id not in _RESERVED:
                if isinstance(value, Mapping):
                    raise ValueError("Expected one decoded sampler row; select a benchmark case and wrap it under task_preferences[task_id]")
                add(attr_id, value, attr_id)

    if has_domains:
        for domain in _DOMAINS:
            group = mapping.get(domain)
            if group is None:
                continue
            if not isinstance(group, Mapping):
                raise ValueError(f"{domain} must be a grouped attribute object")
            flatten(group, domain)

    result = {
        "persona_id": persona_id,
        "source_format": source_format,
        "attributes": [attributes[key] for key in sorted(attributes)],
        "task_preferences": _task_preferences(mapping.get("task_preferences")),
    }
    if "provenance" in mapping:
        result["provenance"] = _json_copy(mapping["provenance"], "provenance")
    metadata = mapping.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be an object")
    metadata = _json_copy(metadata, "metadata")
    for key in _METADATA:
        if key in mapping:
            if key in metadata and metadata[key] != mapping[key]:
                raise ValueError(f"Conflicting metadata for {key}")
            metadata[key] = _json_copy(mapping[key], key)
    if metadata:
        result["metadata"] = metadata
    return result


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate input key: {key}")
        result[key] = value
    return result


def load_profile(path: str | Path) -> dict[str, Any]:
    """Read one JSON/YAML profile, or a single-record sampler JSONL file.

    JSON uses only the standard library. YAML needs the optional PyYAML package;
    this function never installs dependencies or executes YAML object tags.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    suffix = path.suffix.lower()
    if suffix in (".json", ".jsonl"):
        if suffix == ".jsonl":
            lines = [line for line in text.splitlines() if line.strip()]
            if len(lines) != 1:
                raise ValueError(f"{path}: expected one profile in JSONL; select one row from the dataset")
            text = lines[0]
        try:
            raw = json.loads(text, object_pairs_hook=_unique_object)
        except ValueError as exc:
            raise ValueError(f"{path}: invalid JSON profile: {exc}") from exc
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise ValueError("YAML profiles require optional PyYAML. Install it with 'python -m pip install PyYAML', or export the profile as JSON.") from exc

        class UniqueSafeLoader(yaml.SafeLoader):
            pass

        def construct_mapping(loader, node, deep=False):
            loader.flatten_mapping(node)
            pairs = [(loader.construct_object(k, deep=deep), loader.construct_object(v, deep=deep)) for k, v in node.value]
            try:
                return _unique_object(pairs)
            except TypeError as exc:
                raise ValueError("YAML profile keys must be scalar strings or task identifiers") from exc

        UniqueSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping)
        try:
            raw = yaml.load(text, Loader=UniqueSafeLoader)
        except (yaml.YAMLError, ValueError) as exc:
            raise ValueError(f"{path}: invalid YAML profile: {exc}") from exc
    else:
        raise ValueError(f"Unsupported profile extension {suffix!r}; use .json, .jsonl, .yaml or .yml")
    return normalize_profile(raw)
