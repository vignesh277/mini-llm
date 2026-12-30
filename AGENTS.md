# AGENTS.md

> Every change should leave the learner better able to explain, verify, and reproduce what they built.

This file is the canonical collaboration guide for all coding agents working on `mini-llm`.

## 1. Purpose & Learning Ethos

- **Understanding over model strength (Ship-First, Learn-From-Shipped):** Follow the goals, honest expectations, and Interview-Ready Checklist in `README.md`. User preference (2026-12-29): **ship-first fast-track** — deliver complete, clean, readable, verified implementations of the modern LLM stack (`src/minillm/`) first so the learner can run, inspect, break, and master every component afterward (deferring toy Stages 3A/3B until after shipping).
- **Stage status precision:** Distinguish **implemented**, **verified**, **trained**, and **understood by the learner**. `README.md`'s `Built` status means implemented + verified; only the user can mark a stage **Done** after answering its interview checklist without notes.
- **Explainability over frameworks:** Prefer clear Python and explicit tensor-shape comments over opaque abstractions.
  - **Allowed runtime stack:** Python stdlib, `torch` (including `F.scaled_dot_product_attention` and `torch.compile`), `numpy`, `matplotlib`, plus Hugging Face `tokenizers` and `datasets` strictly for fast data tokenization and dataset loading.
  - **Allowed dev tooling:** `pytest` (or stdlib `unittest`) for tests and `nbformat` for notebook normalization.
  - **Disallowed for taught components:** Do not hide core model or training mechanics behind high-level wrappers (e.g., PyTorch Lightning, HF `Trainer`, `transformers` model classes). Ask user approval before adding any other dependency.

## 2. Sources of Truth

Keep every fact in one canonical location; do not duplicate roadmaps, paper summaries, or hyperparameters here.

| File | Owns |
| :--- | :--- |
| `README.md` | Project goal, honest expectations, fast-track & stage roadmap, stage status, interview-ready checklist |
| `docs/HLD.html` | Visual High-Level Design (architecture, tensor shapes, data/training/SFT flows, 200-CU plan) |
| `changelog/` | Per-agent build logs (`YYYY-MM-DD_<scope>_<agent>.md`) explaining what was built, why, and verified interfaces |
| `DATA_LICENSES.md` | Dataset provenance, upstream licenses, attribution rules, and disallowed sources |
| `THIRD_PARTY_NOTICES.md` | MIT/Apache notices for any adapted open-source code |
| `research/CONTEXT.md` | Paper-grounded architectural hypotheses & engineering notes (update from measured results) |
| `research/README.md` | Citations and stage reading map for the 30 papers fetched by `research/download_papers.py` |
| `research/MEASUREMENTS.md` | Append-only benchmark & run ledger (create before citing the first real measurement in any doc) |
| `AGENTS.md` | Durable engineering rules, verification gates, compute/persistence contracts, agent coordination |

## 3. Stage Boundaries, Code Layout & Python

- **Respect stage scope:** Work within the requested stage; never implement later stages unasked.
- **Preserve completed lessons:** Treat finished stages as behaviorally stable (no unasked API or behavior changes). Documented bugfixes, compatibility updates, and pedagogical improvements are allowed with a clear note in the commit/handoff. Later stages should import or build forward rather than mutating earlier stages to fit later scale.
- **Code layout:** Keep Stage 1 preserved untouched under `src/stage1/` (stdlib-only). Keep the fast-track modern LLM stack cleanly modular under `src/minillm/` (`config.py`, `tokenizer/`, `model/`, `data/`, `training/`, `inference/`), with thin CLI scripts in `scripts/`, thin Colab launchers in `notebooks/`, visual architecture in `docs/HLD.html`, per-agent logs in `changelog/`, and automated tests in `tests/`. Extract shared utilities only when repeated code creates real maintenance friction, not speculatively.
- **Zero-dependency Stage 1 core:** `src/stage1/` must remain Python stdlib-only (no third-party imports).
- **Colab Python compatibility:** Target **Python >= 3.10** (even if local Python is newer). Never pin `torch` against Colab's preinstalled build (reinstalling wastes compute units); record observed versions in measurements instead.

## 4. Verification Ladder & Stage Gates

Verified commands today (run from the repository root):

```bash
python3 src/stage1/autograd.py
python3 src/stage1/bigram_lm.py
.venv/bin/pytest -v
```

Add lightweight automated tests (`unittest` or `pytest`) as Stages 2+ grow and keep this command block current.

Run checks CPU-first before spending GPU compute units:

1. **CPU smoke mode:** Every GPU training script (Stages 3B–6) must support a `--smoke` tiny-config CPU run targeting `<60s` on laptop CPU.
2. **Stage verification targets** *(today only Stage 1's numerical gradient check and seeded loss drop run; the rest are targets for tests as stages are built or updated)*:
   - **Stage 1:** numerical gradient match (within float tolerance), shared-node `+=` accumulation (e.g., `a * a`), finite loss (no `log(0)` underflow), seeded loss drop. Target sampling contract (not yet implemented in `src/stage1/bigram_lm.py` or the Stage 1 notebook): `temperature == 0` uses greedy argmax; `temperature < 0` raises `ValueError`.
   - **Stage 2:** lossless UTF-8/emoji/whitespace/special-token round-trip; deterministic merges/serialization; educational vs fast encoder parity on identical vocab, merge ranks, and pre-tokenization.
   - **Stage 3A:** split train/val by document/word *before* windowing; scalar vs PyTorch forward/grad parity on identical weights; tiny-batch overfit.
   - **Stage 3B:** tensor shapes; causal isolation (perturbing future tokens does not alter earlier logits); single-batch overfit.
   - **Stage 4:** explicit attention vs SDPA parity; GQA (`kv_heads == q_heads`) == MHA; KV-cache vs uncached decode parity; finite grads; LR sweep; resume test; throughput/CU measurement.
   - **Stage 5:** hold out validation docs before tokenizing/sharding; `uint16` shard integrity (assert `0 <= token_id < 65536` *before* casting + manifest); exact param & token counts; short 125M target-config pilot before committing the full run.
   - **Stage 6:** inspect shifted/truncated labels to verify loss masks everything except assistant turns and intended turn-end tokens; compare base vs SFT on fixed held-out prompts (val loss can rise while chat quality improves).
3. **Sanity checks:** For approximately uniform random initialization, verify step-0 loss ≈ `ln(vocab_size)` and prove single-batch overfit before scaling.
4. **GPU Run Card:** Because agents cannot execute Colab runtimes directly, accompany every GPU script handoff with: runtime type, exact command, estimated CU & wall-clock time, expected step-0 loss (when applicable), and abort criteria.
5. **Honest reporting:** Quote real observed command output and explicitly list skipped or unverified checks (e.g., missing local `torch`). Never claim a change "should work."

## 5. Notebook Discipline

- **Stages 1–3A:** Teaching notebooks may stay self-contained for zero-setup Colab upload. Whenever editing code duplicated between `src/` and a notebook, update and run both and record parity in the handoff (promote to automated parity checks once a test suite exists).
- **Stage 3B:** Transition stage — keep reusable model/attention implementations in `src/` and use the notebook for derivations and attention-weight visualization.
- **Stages 4–6:** Thin Colab launchers and visualization notebooks invoking resumable training scripts in `src/`.
- **Clean diffs:** Commit notebooks with cell outputs cleared unless visual inspection is explicitly requested. Preserve existing JSON serialization on small edits; use one canonical `nbformat` serializer for new notebooks or dedicated normalization commits. Never mix formatting churn with substantive changes.

## 6. Compute Budget, Data Shards & Checkpointing

- **Current account profile (mutable observation, observed 2026-12-29 — re-verify before large runs):** Google AI Pro with 200 compute units; CPU (~0.08 CU/hr, 12.7 GB RAM, 225.8 GB ephemeral disk, High-RAM toggle), `T4`, `L4`, `A100`, `G4 GPU`, plus `v5e-1` and `v6e-1` TPUs (`H100` unavailable).
- **Accelerator policy:** Prefer local CPU over Colab CPU whenever practical; use Colab `T4` for Stage 3B and standard PyTorch CPU/CUDA for Stages 4–6. Keep TPU/XLA/JAX outside default scope unless explicitly requested.
- **Measure end-to-end tokens per CU:** Evaluate available compatible CUDA GPUs (`L4`, `A100`, `G4`) using `tokens/CU = training_tokens / (elapsed_hours * CU_per_hour)` (preferring observed CU consumption when available) *including* setup, shard staging, and `torch.compile` warmup — not steady-state tokens/sec alone. Benchmark `G4` before trusting PyTorch/SDPA/`torch.compile` parity. Always run a short 125M target-config pilot (confirming micro-batch size, VRAM headroom, and CU/token) before committing the main Stage 5 budget.
- **Data shards:** Pre-tokenize pretraining corpora (V2 default per `DATA_LICENSES.md`: `HuggingFaceFW/fineweb-edu` `sample-10BT` at a pinned revision; Stage 4 rehearsal: `roneneldan/TinyStories`; SFT default: `OpenAssistant/oasst1` & `oasst2`) into `uint16` shards with a sidecar manifest JSON (dataset revision, split, tokenizer hash, dtype, token counts, checksums, document boundaries). Stage shards on Colab's local ephemeral disk during training while keeping durable copies in Google Drive.
- **Resumable checkpoints:** Save at optimizer-step boundaries with versioned filenames storing config, model, optimizer, scheduler, scaler (if used), step, tokens seen, sampler position, Python/NumPy/Torch/CUDA RNG states, git SHA, and tokenizer hash. Because Google Drive FUSE renames are not reliably atomic, write locally first, copy to a temp path on Drive, verify loadability, publish as current, and retain the previous valid checkpoint. Verify resume equivalence (`N` steps ≈ `k` steps → reload → `N-k` steps on identical batches within dtype tolerance).
- **Measurement provenance:** Tag doc numbers as paper `(NN)` or measured, and label estimates `(est.)`. Never present paper figures or estimates as local measurements. Create append-only `research/MEASUREMENTS.md` before citing the first real measurement (logging date, git SHA, hardware, precision, config, software versions, command, metrics, and CU cost) and reference it from `research/CONTEXT.md`. Note: with natural-log NLL, `BPB = summed_val_NLL / (UTF8_target_bytes * ln(2))` — do not compute BPB from mean per-token loss.

## 7. Multi-Agent Coordination & Never List

- **Task roles, not fixed model roles:** All agents follow the same rules; rotate author, reviewer, and integrator roles per task.
- **Inspect git first:** Run `git status` before editing. Never overwrite, revert, or reformat uncommitted work you do not own — ask first.
- **Parallel safety:** Keep parallel tasks on disjoint file paths or separate worktrees/branches. Allow only one agent per `.ipynb` per task/branch and one writer at a time for shared docs (`README.md`, `research/CONTEXT.md`). Agree on interfaces before parallel coding.
- **Independent review:** For consequential math, tokenizer, data-pipeline, training-loop, or checkpoint changes, have a different agent review the diff and re-run verification commands when another agent is available; otherwise perform and report a dedicated self-review.
- **Changelog & handoff discipline:** After completing a build or consequential edit, each agent MUST write or update its own concise file in `changelog/` (`YYYY-MM-DD_<scope>_<agent>.md` — one file per agent/task to avoid merge conflicts; follow `changelog/README.md`: *What built*, *Why / design choices*, *Key interfaces*, *Verification*). Keep chat/PR handoffs concise:

```text
Changed: <files + stage/objective>
Verified: <commands run + key observed output>
Unverified / Risks: <skipped checks or open issues>
Next: <single concrete next step>
```

- **Never:**
  - Commit research PDFs (including local files not in `research/download_papers.py`), datasets, checkpoints, weights, or secrets.
  - Cite stray local PDFs as part of the 30-paper library in `research/README.md`.
  - Fabricate measurements, weaken parity tests to make them pass, or skip CPU verification before GPU runs.
  - Add a project `CLAUDE.md` or `GEMINI.md` unless a client fails to load `AGENTS.md`; prefer client config (e.g., Gemini `context.fileName`) or, if a shim is required, make `@AGENTS.md` its first line and never duplicate rules (adding a project `CLAUDE.md` suppresses Claude's default `AGENTS.md` loading).
  - Push to remotes or rewrite git history unless explicitly asked.
