# Editorial: The Assistant That Forgot Its Rules

All three bugs need a chat that is too long, so every short demo passes.

**The rules were treated as old messages (`window.py`).** The system message is the first one in the chat, so "keep the newest" drops it first. The model still answers fluently, but without its instructions. Nothing raises an error, which makes this the most dangerous of the three.

**Calls and results were separated (`groups.py`).** Trimming one message at a time can cut between a tool call and its result. Model APIs reject such a request. Whether it happens depends on the exact length of the chat, so it looks random.

**The count was too low (`budget.py`).** Each message also costs a few tokens for its role and separators. With long messages this is a rounding error. With many short ones it is most of the total.

## Why the test matters
Pick the budget so that the cut falls exactly between a call and its result. Trying a **range** of budgets and checking the rules for each one is more reliable than one hand-picked example, and it is how the grader works.

## In practice
- Use the model's own tokenizer to count. Words are only used here to keep the example small.
- Dropping old messages loses facts such as the order number. Many systems replace them with a short summary, which also has to fit in the budget.
- Moving the start of the window on every turn breaks prompt caching. Trimming in larger steps is often cheaper.
