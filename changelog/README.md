# Agent Changelog

Every agent working on `mini-llm` (Gemini Neon, GPT 6.3 Astra, Claude Opus 5.5, or future agents) records a concise entry here after shipping a milestone or consequential change so other agents can quickly understand **what** was built, **why**, and **which interfaces are frozen**.

## Naming Convention (Conflict-Free in Parallel Work)

Create one small file per task/agent (never edit another agent's log file):

```text
changelog/YYYY-MM-DD_<short-scope>_<agent>.md
```

Examples:
- `2026-12-29_phase-a-foundation_gemini.md`
- `2026-12-29_phase-b-data-pretrain_astra.md`
- `2026-12-29_phase-b-sft-inference_opus.md`

## Keep Entries Short (~20–40 lines)

```markdown
# <Title>

- **Agent:** <name / model>
- **Date:** YYYY-MM-DD
- **Files:** <paths created or modified>

## What Was Built
- <2-5 concise bullets>

## Why / Key Design Decisions
- <tradeoffs, invariants, bugfixes — why this instead of alternatives>

## Frozen Interfaces (For Other Agents)
- <key functions, classes, schemas, CLI flags>

## Verified
- <exact commands run + key observed output; list anything unverified>
```
