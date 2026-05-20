---
name: search
description: Alias for retrieving feedback-memory RAG context for a coding request.
---

# Feedback Memory Search

Run this when the user asks to search feedback memories for a request.

```bash
feedback-memory:search <user request words...>
```

`search` is an alias of `context`; it prints retrieved high-scoring feedback memories without running an agent.
