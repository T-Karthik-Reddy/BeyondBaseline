def group_messages(messages):
    """Match results to calls by id."""
    groups, by_call = [], {}
    for message in messages:
        group = by_call.get(message.get("tool_call_id"))
        if group is None:
            group = []
            groups.append(group)
        group.append(message)
        for call in message.get("tool_call_ids", []):
            by_call[call] = group
    return groups
