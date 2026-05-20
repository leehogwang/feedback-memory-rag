---
name: feedback-memory
description: Use when a coding task should reuse previous user-scored RAG feedback memories or save a new 1-5 score after work.
---

# Feedback Memory

Use this skill to connect Codex work with the repository's `feedback-memory` CLI.

## Before Coding

1. Run the context command with the original user request. Let the CLI auto-select the namespace unless the user explicitly asked for one:

```bash
plugins/feedback-memory/scripts/context.sh <user request words...>
```

2. Read the returned `[Feedback Memory Context]`. The script uses `top_k=5` and `min_score=4` by default.
3. Use the memories as guidance only. Do not copy old code blindly, and do not claim a memory was retrieved unless the command output contains it.

## After Coding

Ask the user only for a 1-5 score. The user should not have to write the prompt, summary, framework, style, task kind, or namespace manually.

After the user gives a score, the agent must fill the storage fields itself:

- `prompt`: the original user request
- `result-text` or `result-file`: the delivered work/result text; the CLI uses the LLM to generate the stored summary
- `namespace`: omit unless explicit routing is needed; the CLI auto-selects from the prompt
- `framework`, `style`, `task_kind`: infer short metadata labels from the work when useful, otherwise use the wrapper defaults

```bash
plugins/feedback-memory/scripts/remember.sh --prompt <user request words...> --result-text <agent result text words...> --score <score>
```

If the user says to skip saving, do not call `remember.sh`.

## Notes

- This plugin does not generate answers by itself.
- For direct CLI use, `feedback-memory <user request words...>` runs the default Codex-backed flow: retrieve context, run Codex, ask for a 1-5 score, then remember the result.
- All Pinecone and OpenAI work stays inside the existing `feedback-memory` CLI.
- Required environment variables are the same as the main project: `OPENAI_API_KEY`, `PINECONE_API_KEY`, and `PINECONE_INDEX_NAME`.
