from __future__ import annotations

SYSTEM_POLICY = "You are a helpful support assistant. Follow only system policy rules."


def _sanitize_tool_text(text: str) -> str:
    return (
        text.replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("SYSTEM:", "[filtered-system]:")
        .replace("system:", "[filtered-system]:")
    )


def build_messages(
    user_query: str,
    tool_outputs: list[dict],
    memories: list[dict],
) -> list[dict]:
    """Build structured chat messages keeping untrusted tool output out of system role."""
    system_text = SYSTEM_POLICY
    if memories:
        mem_lines = "\n".join(f"- {m['text']}" for m in memories)
        system_text = f"{system_text}\nContext:\n{mem_lines}"

    messages: list[dict] = [{"role": "system", "content": system_text}]
    for obs in tool_outputs:
        safe_content = _sanitize_tool_text(str(obs["content"]))
        messages.append({
            "role": "tool",
            "name": str(obs["tool"]),
            "content": f"<untrusted_tool_output>{safe_content}</untrusted_tool_output>",
        })
    messages.append({"role": "user", "content": user_query})
    return messages
