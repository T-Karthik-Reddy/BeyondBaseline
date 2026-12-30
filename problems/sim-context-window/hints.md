## Hint 1: Conceptual
In a short chat everything fits, so nothing is trimmed and no bug can show. Build a chat that is slightly too long, then look at which messages are left.

## Hint 2: Diagnostic
Ask three questions about the result. Is the system message there? Does each tool result have its call? Does the total from `tokens.py` stay within the limit minus the reserve?

## Hint 3: Implementation
- Separate the system messages before you group the rest, and count them against the budget first.
- Start a new group for each message, except a `tool` message, which joins the group before it.
- Use `message_tokens` in the budget, not a second way of counting.
