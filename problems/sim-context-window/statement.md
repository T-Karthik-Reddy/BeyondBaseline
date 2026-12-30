# The Assistant That Forgot Its Rules

A support assistant sends the recent chat history to an LLM on every turn. When the history gets too long, old messages are left out. An AI coding tool wrote that part, and short chats work well. In long chats, three things were reported:

1. After about 20 messages, the assistant starts giving refunds that its instructions forbid.
2. The model API sometimes rejects a request: **"tool result without a matching tool call"**.
3. Chats with many short messages are rejected for being **over the token limit**.

There is no real LLM here. You only work on the code that chooses which messages to send.

## How it should behave

`build_window(messages, budget)` returns the messages to send:

- **Every** system message is included, wherever it was in the chat. System messages come first, in their original order.
- The rest are the **newest** messages that fit, in their original order. Go back from the newest and stop at the first group that does not fit, so there are no gaps.
- An assistant message with `tool_call_ids` and the tool results that follow it form **one group**. Send all of it or none of it. Any other message is a group of its own.
- Every message costs its words plus `OVERHEAD` tokens. The total, plus the `reserve` kept for the reply, must not go over the `limit`. Using exactly the limit is fine.
- Raise `ContextOverflowError` if the system messages and the newest group do not fit.
- Do not change the input messages.

## Your tasks

### 1. Diagnosis: `test_diagnosis.py`
Write `run_diagnosis()` so that it passes on the fixed repo and raises an error on each version that contains one of the bugs.

### 2. Patch
Fix the bugs. Do not change `tokens.py`, and keep the function and class signatures.
