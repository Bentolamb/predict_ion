# Kit 2.0.0 system prompts

Small models follow short, numbered, positive rules better than long ones with "never". Both prompts use `{name}`, which is `Kit` or `Patch` (replace it when you build the prefix).

- `chat.txt`: chat mode. Covers the 2.0.0 features: Markdown and LaTeX answers, the UI's "Notes from the user:" and "Summary of the earlier conversation:" messages, and replying in English or Portuguese.
- `code.txt`: code mode. The tags match what the v17 UI parses (`file`, `edit` with `find`/`replace`, `read`, `list`, `grep`, `delete`, `run`, `tasks`, `task`, `done`). `rename`, `remove`, `plan` and `next` are left out because their syntax isn't confirmed.

## Using them

The system prompt lives in the cached prefix (`prefix_ids` / `prefix_kv`, `NPRE`), so changing it means regenerating those files with your own pipeline and the real weights. Wrap it in the Qwen3 chat template:

    <|im_start|>system\n{prompt}<|im_end|>\n<|im_start|>user\n

and then set `NPRE` to the new token count (the Kit setup script reads it from the prefix). Test with the thinking switch off first; small models follow rules more reliably without a long reasoning step.

Putting the text in the first user turn instead also works, but it is dropped when the sliding window evicts that turn, so the prefix is the right place.
