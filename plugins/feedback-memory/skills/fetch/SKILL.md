---
name: fetch
description: Fetch one stored feedback-memory record by vector ID.
---

# Feedback Memory Fetch

Run this when the user asks to inspect a specific saved feedback memory.

```bash
feedback-memory:fetch <memory-id>
```

If the ID starts with a known namespace prefix such as `frontend-`, the CLI derives the namespace automatically.
