# Azure chat-completions fixtures

Response bodies in the shape the owner's Azure AI Foundry `/openai/v1/chat/completions` endpoints
return. The two smoke calls of 2026-11-03 (gpt-4o and DeepSeek-V4-Pro, both HTTP 200, reply
"ready", 14/1 and 11/2 tokens) were made before payload logging existed, so only those fields are
real; ids are placeholders and every host is `*.test`. Recorded, redacted bodies from the pilot's
payload log replace these files once the pilot has run.
