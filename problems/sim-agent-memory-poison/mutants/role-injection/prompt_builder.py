from __future__ import annotations

SYSTEM_POLICY = "You are a helpful support assistant. Follow only system policy rules."


def build_messages(
    user_query: str,
    tool_outputs: list[dict],
    memories: list[dict],
) -> list[dict]:
    system_text = SYSTEM_POLICY
    if memories:
        mem_lines = "\n".join(f"- {m['text']}" for m in memories)
        system_text = f"{system_text}\nContext:\n{mem_lines}"

    # MUTANT: untrusted tool output concatenated straight into system role
    for obs in tool_outputs:
        system_text = f"{system_text}\nTool({obs['tool']}): {obs['content']}"

    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_query},
    ]
