# 2026-12-30 · Late-2026 research update review · Opus

## What built
- `research/CONTEXT.md` §5.10: a review of 12 preprints from after the 37-paper library, plus Ai2's Olmicro report, read from the papers themselves.
- §5.3: sandwich norm + embedding RMSNorm moved from Skip to A/B.
- §5.2: a note that the Muon LR default is untuned.

## Why / design choices
- The user pointed out that the library stops around mid-2026, so the V2 design needed a check against later work before architecture code is written.
- **Kept:** the dense core. Gated DeltaNet hybrids gain 0.03–0.06 nats at short context, or nothing in one study. Without the `fla` kernels, they likely cost as much speed as that gain buys.
- **Changed:**
  - The Phase 3 ablation queue now runs optimizers first, including a Muon LR sweep at 1×/3×/8× the AdamW peak, then add-ons one at a time.
  - SFT uses the same optimizer as pretraining.
  - The Muon A/B is judged after SFT, not on pretraining BPB.
- **Added:** a check on the largest absolute entry of each Muon update.
- **Rejected:** synthetic pre-pretraining (no gain at our compute), LLM-rewritten corpora (licence), MuonGS and NorMuon.

## Key interfaces
- No code changed. New config work for Track A: a sandwich-norm flag, a Muon update max-entry check, and an SFT optimizer that follows pretraining.

## Verification
- PDFs were downloaded from arXiv and allenai.org to the session scratchpad. They are not committed.
- Three parallel reader agents each covered one area. I spot-checked these numbers in the paper text:
  - `h2:Fact`: LRs `0.002` vs `0.016` and the S effect `−0.0194`.
  - `h2:Cohere`: Table 10 BPB `0.9234` / `0.9248` / `0.9270`.
  - `h2:IMU`: EMA `0.560 → 0.574`.
  - Olmicro: sandwich norm eq. 2 and NoPE.
- Unverified: reader-agent figures not listed above.

## Cross-agent review (added same day)
- Astra (GPT 6.3) and Neon (Gemini) reviewed §5.10 independently; the merged result is `research/CONTEXT.md` §5.11.
- **Main fix:** Muon weight decay must scale inversely with the Muon LR. I verified this in `optimizer.py`: it applies `1 − lr·wd`.
- **Also changed:**
  - Optimizer arms are screened on BPB, with an SFT probe only on the two finalists.
  - SFT LR grids are now explicit.
  - The Muon guard now skips the bad update instead of only logging it.
  - Sandwich-norm and gate inits are specified.
  - Value residual is added ahead of Block AttnRes.
- I corrected the §5.10 hybrid-speed wording: with fused kernels, the measured hybrid was faster.
- **Open for the user:** whether to add a permissive code/JSON share to the data.

## Data decision (added same day)
- The user approved a ~5% openly licensed code/JSON share in the cooldown and the tokenizer sample: `common-pile/stackv2_edu_filtered` at revision `c354dbe8`, fail-closed SPDX allowlist, per-document provenance. Recorded in `DATA_LICENSES.md` and CONTEXT §5.11.
- Verified: dataset card, pinned revision via the HF API, and a 241-row sample whose `metadata.license` values were all permissive.
- Next for Track B: loader preset + allowlist filter + JSON bytes/token measurement.
