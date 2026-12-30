def group_messages(messages):
    """Split the chat into groups that are kept or dropped together."""
    return [[message] for message in messages]
