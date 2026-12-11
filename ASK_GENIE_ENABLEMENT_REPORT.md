# Ask Genie Enablement Report

**Status: Groq startup passes but answers are rate-limited; Gemini is available as an unconfigured alternative.**

## Provider verification

| Check | Result |
|---|---|
| Configured provider | `groq` |
| Active model | `qwen/qwen3.8-27b` |
| Groq API key present | Yes (value not recorded) |
| Groq client | Initialized |
| Startup generation probe | Passed |
| Answer generation | Rejected by the model's ITPM rate limit |

The running app is using the `.env` copied into this worktree. Its startup probe
verified Groq, the index, and retrieval. User answer attempts then returned Groq
error `413 rate_limit_exceeded`: the on-demand tier limit is 7,000 input tokens per
minute, while reported requests were about 14,400. This is a quota/payload limit,
not a missing or rejected API key.

## Gemini alternative

A Gemini provider adapter is now available, using the official `google-genai` SDK
and defaulting to `gemini-4-hydrogen`. The local `.env` currently has no
`GEMINI_API_KEY`, so Groq remains the active provider. Google AI Studio's free
tier has model-specific quotas, and submitted content may be used to improve
Google products. The adapter was tested with an injected fake client; no Gemini
API request was made.

## NCERT and retrieval readiness

The supplied PDFs were copied locally into the ignored `data` tree and ingested:

| Metric | Result |
|---|---:|
| PDF files processed | 100 |
| Pages extracted | 1,887 |
| Chunks indexed | 6,326 |
| Subject counts | Biology 1,474 · Chemistry 2,319 · Physics 2,533 |
| NCERT chapter records | 79 |
| Index ready | Yes |
| Page-level parser warnings | 18 |

The page warnings are PyPDF token/decompression limits; affected pages were skipped.
No OCR was used. The PDFs and generated vector index remain Git-ignored.

## Outcome

The app and provider are enabled, but answers will fail while Groq rejects requests
over the account's ITPM limit. Wait for the quota window to clear and retry once. If a
single short question still fails, reduce retrieved context/history or select a model
or Groq tier with a higher ITPM allowance. The key must remain local and uncommitted.

## Local verification

- `python -m pytest -q`: **257 passed**
- `python scripts/offline_check.py`: **passed**
- `python -m compileall -q .`: **passed**
- Groq startup verification: **passed**; answer requests hit the documented ITPM limit
- Gemini SDK construction/configuration: **passed**; no API call made
