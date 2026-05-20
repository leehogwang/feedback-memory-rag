---
name: context
description: Retrieve feedback-memory RAG context for a coding request without running an agent.
---

# Feedback Memory Context

Run this when the user asks to inspect or inject feedback-memory context before coding.

```bash
feedback-memory:context <user request words...>
```

Use the returned `[Feedback Memory Context]` as guidance only. Do not claim a memory was retrieved unless the command output contains it.
