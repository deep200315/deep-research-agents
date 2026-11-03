# Azure chat-completions fixtures

- `chat_tool_call_gpt4o.json` and `chat_judge_deepseek.json`: response bodies recorded from the
  10-question pilot of 2026-11-03 (run `a8cf7b81-687b-44e1-b910-133b97b46680`, calls `c000004` and
  `c000026`), already redacted by runlog (keys and endpoint hosts). Only response bodies are kept:
  request bodies carry RBI page text, which stays local.
- `chat_smoke_gpt4o.json`: the one-call smoke test of 2026-11-03, made before payload logging
  existed. Only its reply ("ready") and token counts (14 in, 1 out) are real; the rest follows the
  recorded shape above.
