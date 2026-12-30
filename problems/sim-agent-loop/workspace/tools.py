"""Local tools the agent can call. This file is correct; do not change it."""


class ToolError(Exception):
    """An expected tool failure, such as a timeout or a bad argument."""


class RunawayAgentError(RuntimeError):
    """Raised when an agent makes so many calls that it is clearly stuck."""


class ToolRegistry:
    def __init__(self, tools, hard_limit=100):
        self.tools = dict(tools)
        self.hard_limit = hard_limit
        self.calls = []

    def call(self, name, args):
        self.calls.append((name, dict(args)))
        if len(self.calls) > self.hard_limit:
            raise RunawayAgentError(f"more than {self.hard_limit} tool calls in one run")
        if name not in self.tools:
            raise ToolError(f"unknown tool: {name}")
        return self.tools[name](**args)
