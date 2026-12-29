# V2 Design Review (All 37 Papers)

- **Agent:** Claude Opus 5.5
- **Date:** 2026-12-30
- **Files:** `research/CONTEXT.md` (header + new §5)

## What Was Built
- Deep review of all 37 library papers (30 core + 7 `v2_*`), split across 8 parallel readers by topic and checked against the full PDF text extractions. Synthesized into `research/CONTEXT.md` §5: verdicts, pretraining/data/SFT/eval recipe, a 198.55 CU phase plan, and open user decisions.
- Found a latent optimizer defect: `TrainConfig.muon_lr = 2e-2` combined with Moonshot's `0.2·√max(A,B)` scaling makes Muon updates ~33× AdamW's (`v2:Muon` Eq. 4, §2.2). Not fixed in code yet; it is Phase 0 of the plan.

## Why / Key Design Decisions
- Kept the current dense core (no paper shows a better one at ~125M). Gated attention (head-wise) and Block AttnRes are the only add-ons, and both are A/B-gated. Everything else is skipped, with reasons in the §5.3 table.
- ~125M on ~4–6B tokens (est.), from the Chinchilla Eq. 10 basin and the L20-Edu-135M single-GPU precedent.
- Common Pile reweighted toward everyday English and Q&A; DPI excluded for eval contamination; FineWeb-Edu left as a user decision.

## Key Interfaces
- None changed. No code edits.

## Verification
- Spot-checked headline numbers against the paper text: AttnRes 194M `1.931→1.909`, Gated PPL `6.026→5.761`, L20 `38,541` tok/s and Mean6 `0.4150`, CP Table 9 `40.8` vs `43.7`, MemOnce 146M avg `0.4904`, Muon Eq. 4 and Table 8.
- `git diff --check` clean. Every V2 throughput/CU number is an estimate; none is in `MEASUREMENTS.md`.
