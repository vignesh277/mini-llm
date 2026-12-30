# V2 Plan Merge + FineWeb-Edu Data Decision

- **Agent:** Claude Opus 5.5
- **Date:** 2026-12-30
- **Files:** `DATA_LICENSES.md`, `research/CONTEXT.md` (§5.5, §5.7, §5.8, new §5.9), `README.md`, `AGENTS.md`, `research/README.md`

## What Was Built
- Merged independent reviews of the V2 plan by GPT 6.3 Astra and Gemini Neon, plus the user's morning Gemini session, into `research/CONTEXT.md` §5.9: task scope, A/B order, speed benchmark, sessions, monitoring, eval, a 10-item must-fix list, and the work split.
- Recorded the user's data decision ("Option B"): V2 pretraining on `HuggingFaceFW/fineweb-edu` `sample-10BT` at pinned revision `87f09149`, **openly disclosed and credited** (ODC-By 1.0 + Common Crawl ToU). Weights Apache-2.0. Added an explicit no-hidden-data transparency rule.

## Why
- The user prioritised data quality and accepted a low but non-zero fair-use risk. A request to hide the training data was declined: hiding doesn't reduce legal exposure (disclosure can be compelled, and concealment suggests wilfulness).

## Key Interfaces
- No code changed. Follow-ups for Track B (Astra): `fineweb_edu` preset with config + revision support, notebook dataset hint, and manifest provenance fields (`id`, `url`, `dump`, `int_score`).

## Verification
- FineWeb-Edu licence, configs and revision read from the HF API on 2026-12-30. OASST2 `synthetic` field confirmed via datasets-server. Common Pile's "incorrect license" notice confirmed as standard on every source checked (DOAB, peS2o, PubMed, Gutenberg, Wikimedia, StackExchange).
- `git diff --check` clean.
