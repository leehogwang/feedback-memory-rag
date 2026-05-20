---
name: remember
description: Store a scored feedback memory after asking the user for a 1-5 score.
---

# Feedback Memory Remember

Use this after coding only when the user has provided a 1-5 score. The user should not write the summary.

```bash
feedback-memory:remember --prompt <original request words...> --result-text <agent result text words...> --score <score>
```

The CLI generates the stored summary with the LLM, auto-selects the namespace when omitted, embeds the memory, and upserts it to Pinecone.
