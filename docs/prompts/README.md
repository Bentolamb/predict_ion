# Kit 2.0.0 system prompts

Kit is Qwen3-0.6B. It follows short, concrete rules better than long, abstract ones. Both prompts are written for that: few rules, numbered, one example, no "never" lists.

- `kit-chat.txt`: chat mode (about 130 tokens).
- `kit-code.txt`: code mode. Tags match what the v17 UI parses: `file`, `edit` (`find`/`replace`), `read`, `list`, `grep`, `delete`, `run`, `tasks`, `task`, `done`. The UI also parses `title`, `rename`, `remove`, `plan` and `next`; their exact syntax is not confirmed, so they are left out on purpose.

## Using them

The system prompt lives in the cached prefix (`prefix_ids` / `prefix_kv`, `NPRE`), so changing it means regenerating those files with your own pipeline and the real weights. Wrap it in the Qwen3 chat template:

    <|im_start|>system\n{prompt}<|im_end|>\n<|im_start|>user\n

and then set `NPRE` to the new token count (the Kit setup script reads it from the prefix). Test with the thinking switch off first; small models follow rules more reliably without a long reasoning step.

Putting the text in the first user turn instead also works, but it is dropped when the sliding window evicts that turn, so the prefix is the right place.
