"""Task-local JSON schemas for explicit model-selected physical skills."""

def action_schema(name, required=None, optional=None):
    properties = {"skill": {"type": "string", "enum": [name]}, **(required or {})}
    properties.update({key: {"anyOf": [value, {"type": "null"}]} for key, value in (optional or {}).items()})
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}

def choice(*values):
    return {"type": "string", "enum": list(values)}

POSITIVE = {"type": "number", "exclusiveMinimum": 0}
