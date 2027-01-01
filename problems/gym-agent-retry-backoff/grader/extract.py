import json, solution


def run_extract(seed: int = 606):
    state = {"n": 0}
    def flaky():
        state["n"] += 1
        if state["n"] <= 3:
            raise TimeoutError("rate limited")
        return "ok"
    res, delays = solution.call_with_retry(flaky, max_retries=4, base_delay=0.5, max_delay=1.5)
    bad_raised = False
    try:
        def bad():
            raise ValueError("bad schema")
        solution.call_with_retry(bad, max_retries=3)
    except ValueError:
        bad_raised = True
    return {"res": res, "delays": delays, "bad_raised": bad_raised}


if __name__ == "__main__":
    print(json.dumps(run_extract()))
