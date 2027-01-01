def validate_tool_call(payload: dict, schema: dict):
    errors = []
    props = schema.get("properties", {})
    for req in schema.get("required", []):
        if req not in payload:
            errors.append(f"missing required key: {req}")
    for key, val in payload.items():
        if key not in props:
            errors.append(f"unknown key: {key}")
            continue
        spec = props[key]
        t = spec.get("type")
        if t == "int" and (not isinstance(val, int) or isinstance(val, bool)):
            errors.append(f"{key} must be int")
            continue
        if t == "str" and not isinstance(val, str):
            errors.append(f"{key} must be str")
            continue
        if "enum" in spec and val not in spec["enum"]:
            errors.append(f"{key} not in enum")
        if "min" in spec and isinstance(val, (int, float)) and val < spec["min"]:
            errors.append(f"{key} below min")
        if "max" in spec and isinstance(val, (int, float)) and val > spec["max"]:
            errors.append(f"{key} above max")
    return len(errors) == 0, errors
