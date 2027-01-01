import json
import solution


def run_extract(seed: int = 507):
    schema = {
        "required": ["query", "top_k"],
        "properties": {
            "query": {"type": "str"},
            "top_k": {"type": "int", "min": 1, "max": 20},
            "mode": {"type": "str", "enum": ["bm25", "hybrid"]},
        },
    }
    cases = {
        "valid": solution.validate_tool_call({"query": "rag", "top_k": 5, "mode": "hybrid"}, schema)[0],
        "missing": solution.validate_tool_call({"query": "rag"}, schema)[0],
        "extra": solution.validate_tool_call({"query": "rag", "top_k": 5, "drop": True}, schema)[0],
        "bool_int": solution.validate_tool_call({"query": "rag", "top_k": True}, schema)[0],
        "oob": solution.validate_tool_call({"query": "rag", "top_k": 99}, schema)[0],
        "bad_enum": solution.validate_tool_call({"query": "rag", "top_k": 5, "mode": "magic"}, schema)[0],
    }
    return cases


if __name__ == "__main__":
    print(json.dumps(run_extract()))
