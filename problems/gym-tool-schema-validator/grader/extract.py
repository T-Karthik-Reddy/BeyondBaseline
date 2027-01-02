import json
import solution

SEARCH = {
    "required": ["query", "top_k"],
    "properties": {
        "query": {"type": "str"},
        "top_k": {"type": "int", "min": 1, "max": 20},
        "mode": {"type": "str", "enum": ["bm25", "hybrid"]},
    },
}
# A second tool, so answers written for one schema do not pass.
WEATHER = {
    "required": ["city"],
    "properties": {"city": {"type": "str"}, "days": {"type": "int", "min": 0}, "units": {"type": "int", "enum": [1, 2]}},
}
CASES = {
    "valid": (SEARCH, {"query": "rag", "top_k": 5, "mode": "hybrid"}),
    "optional_left_out": (SEARCH, {"query": "rag", "top_k": 5}),
    "at_min": (SEARCH, {"query": "rag", "top_k": 1}),
    "at_max": (SEARCH, {"query": "rag", "top_k": 20}),
    "other_valid": (WEATHER, {"city": "Pune", "days": 0, "units": 2}),
    "missing": (SEARCH, {"query": "rag"}),
    "nothing": (SEARCH, {}),
    "extra": (SEARCH, {"query": "rag", "top_k": 5, "drop": True}),
    "bool_as_int": (SEARCH, {"query": "rag", "top_k": True}),
    "text_as_int": (SEARCH, {"query": "rag", "top_k": "5"}),
    "float_as_int": (SEARCH, {"query": "rag", "top_k": 5.0}),
    "int_as_text": (SEARCH, {"query": 7, "top_k": 5}),
    "none_as_text": (SEARCH, {"query": None, "top_k": 5}),
    "below_min": (SEARCH, {"query": "rag", "top_k": 0}),
    "above_max": (SEARCH, {"query": "rag", "top_k": 21}),
    "bad_enum": (SEARCH, {"query": "rag", "top_k": 5, "mode": "magic"}),
    "other_missing": (WEATHER, {"days": 3}),
    "other_below_min": (WEATHER, {"city": "Pune", "days": -1}),
    "other_bad_enum": (WEATHER, {"city": "Pune", "units": 3}),
    "three_problems": (SEARCH, {"top_k": 99, "mode": "magic"}),
}


def run_extract(seed: int = 507):
    out = {}
    for name, (schema, payload) in CASES.items():
        ok, errors = solution.validate_tool_call(payload, schema)
        out[name] = {"ok": ok, "errors": len(errors)}
    return out


if __name__ == "__main__":
    print(json.dumps(run_extract()))
