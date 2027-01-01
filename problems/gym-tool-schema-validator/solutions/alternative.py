def validate_tool_call(payload: dict, schema: dict):
    errs = []
    props = schema.get("properties", {})
    req = set(schema.get("required", []))
    for k in sorted(req - set(payload.keys())):
        errs.append(f"missing:{k}")
    for k in sorted(set(payload.keys()) - set(props.keys())):
        errs.append(f"extra:{k}")
    for k in sorted(set(payload.keys()) & set(props.keys())):
        v, s = payload[k], props[k]
        if s.get("type") == "int" and type(v) is not int:
            errs.append(f"type:{k}")
        elif s.get("type") == "str" and type(v) is not str:
            errs.append(f"type:{k}")
        else:
            if "enum" in s and v not in s["enum"]:
                errs.append(f"enum:{k}")
            if "min" in s and v < s["min"]:
                errs.append(f"min:{k}")
            if "max" in s and v > s["max"]:
                errs.append(f"max:{k}")
    return (not errs), errs
