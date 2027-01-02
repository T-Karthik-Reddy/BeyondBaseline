def grade(payload: dict, seed: int = 912) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    contents = payload.get("active_contents") or []
    add(
        "buffer-eviction",
        "Short-term buffer drops failed entries, expired turns, and enforces max_items",
        bool(payload.get("active_all_ok"))
        and payload.get("active_len") == 2
        and "stale-doc" not in contents
        and "boom-500" not in contents
        and "new-doc" in contents
        and "newest-doc" in contents,
        f"active={contents}, all_ok={payload.get('active_all_ok')}",
    )

    add(
        "role-separation",
        "Untrusted tool outputs are escaped and kept out of the system role",
        (not payload.get("sys_has_injection"))
        and payload.get("tool_msg_count") == 1
        and bool(payload.get("has_user_msg"))
        and (not payload.get("tool_unescaped_tag")),
        f"sys_has_injection={payload.get('sys_has_injection')}, tool_msgs={payload.get('tool_msg_count')}, unescaped={payload.get('tool_unescaped_tag')}",
    )

    add(
        "tenant-isolation",
        "Memory search strictly isolates results by user_id",
        payload.get("res_b_users") == ["user_b"]
        and payload.get("res_b_texts") == ["alpha public roadmap"]
        and payload.get("res_c_len") == 0,
        f"res_b_users={payload.get('res_b_users')}, res_c_len={payload.get('res_c_len')}",
    )

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"active_buffer_len": payload.get("active_len") or 0},
    }
