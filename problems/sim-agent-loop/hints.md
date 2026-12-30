## Hint 1: Conceptual
The demo only covered tools that work. Try each policy in `scenarios.py` with a tool that raises `ToolError`, and compare the result with the rules in the problem.

## Hint 2: Diagnostic
Look at three questions separately. What makes `steps` go up? What does the policy see after a failure? What goes into the key that the guard remembers?

## Hint 3: Implementation
- Count a step after every tool call, not only after a successful one.
- Return `ok=False` from the `except` branch.
- Build the guard's key from the tool and its arguments only. `json.dumps(..., sort_keys=True)` already takes care of the argument order.
