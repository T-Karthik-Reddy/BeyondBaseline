def group_messages(messages):
    """Split the chat into groups that are kept or dropped together."""
    groups = []
    for message in messages:
        if message["role"] == "tool" and groups:
            groups[-1].append(message)
        else:
            groups.append([message])
    return groups
