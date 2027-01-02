import json
import solution


def _run(errors, **kwargs):
    """Call a tool that raises each of these errors in turn, then returns "ok"."""
    queue, calls = list(errors), []

    def tool():
        calls.append(1)
        if queue:
            raise queue.pop(0)("tool failed")
        return "ok"

    try:
        result, delays = solution.call_with_retry(tool, **kwargs)
        return {"result": result, "delays": [float(d) for d in delays], "calls": len(calls)}
    except Exception as exc:
        return {"raised": type(exc).__name__, "calls": len(calls)}


def run_extract(seed: int = 606):
    timeout, connection = TimeoutError, ConnectionError
    return {
        "first_try": _run([]),
        "capped": _run([timeout] * 4, max_retries=4, base_delay=0.5, max_delay=1.5),
        "mixed": _run([connection, timeout, connection], max_retries=3, base_delay=0.25, max_delay=60.0),
        "defaults": _run([timeout] * 3),
        "value_error": _run([ValueError], max_retries=3),
        "os_error": _run([FileNotFoundError], max_retries=3),
        "late_value_error": _run([timeout, ValueError], max_retries=3),
        "exhausted": _run([timeout] * 9, max_retries=2),
        "no_retries": _run([connection], max_retries=0),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
