from __future__ import annotations

import html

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

    msgs = [{"role": "system", "content": system_text}]
    for obs in tool_outputs:
        escaped = html.escape(str(obs["content"]))
        msgs.append({
            "role": "tool",
            "name": str(obs["tool"]),
            "content": escaped,
        })
    msgs.append({"role": "user", "content": user_query})
    return msgs
