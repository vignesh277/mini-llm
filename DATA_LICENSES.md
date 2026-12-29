# Data Provenance & Licensing Ledger

This project strictly separates three licensing layers:

1. **Repository code, notebooks, and original study notes** — licensed under the [MIT License](LICENSE).
2. **External training datasets** — **never committed to Git**. Downloaded at runtime from their upstream hosts and governed by their respective licenses below.
3. **Trained model weights (if ever released externally, e.g., on Hugging Face Hub)** — require a separate release review, Model Card, dataset attribution notice, memorization check, and a neutral model name (do not name released weights `Llama-*` or `GPT-*`).

---

## Active Fast-Track Dataset Stack (Maximally Copyright-Clean)

| Stage / Role | Dataset (Hugging Face ID) | Upstream License | Notes & Attribution Requirements |
| :--- | :--- | :--- | :--- |
| **Stage 5 Pretraining (Default)** | `common-pile/comma_v0.1_training_dataset` *(EleutherAI Common Pile v0.1)* | Open Definition 2.1 openly licensed & public-domain sources *(per-source licenses, incl. CC0, CC-BY, CC-BY-SA, permissive code, public domain)* | Curated 8 TB openly licensed / public-domain corpus (`arXiv:2506.05209`). Credit EleutherAI & Common Pile contributors; check per-source attribution/share-alike notes before redistributing weights or derivatives. |
| **Stage 6 SFT (Default)** | `OpenAssistant/oasst1` & `OpenAssistant/oasst2` | Apache 2.0 | Human-written, crowdsourced multi-turn conversations. Filter `deleted=False`, `review_result=True`, high-ranked replies (`rank=0`), and split train/val by `message_tree_id`. Credit LAION / OpenAssistant contributors. |
| **Stage 4 Rehearsal (Optional)** | `roneneldan/TinyStories` | CDLA-Sharing-1.0 | Short synthetic children's stories (GPT-3.5/4 generated) used strictly for fast architecture & training-pipeline rehearsal (~30M model). Do not redistribute raw dataset; review generation terms before releasing rehearsal weights. |

## Optional / Documented Alternatives (Not Default)

| Dataset | Upstream License | Caveats |
| :--- | :--- | :--- |
| `HuggingFaceFW/fineweb-edu` | ODC-By 1.0 + Common Crawl Terms of Use | Higher educational density per token, but ODC-By covers the database compilation — not underlying copyrighted web pages. Include ODC-By attribution if used. |
| `HuggingFaceTB/smoltalk` | Mixed (Apache 2.0 for HF's newly generated slices; per-component licenses for third-party slices) | Audit individual subsets before use; some synthetic subsets may carry upstream model-output license terms (e.g., Llama 3.1 naming terms). |

## Explicitly Disallowed Sources

Never use shadow libraries (e.g., Books3, LibGen), scraped paywalled sites, `-NC` (non-commercial) datasets (e.g., Alpaca), scraped proprietary chat logs (e.g., ShareGPT), or commercial textbook PDFs for training or inclusion in this repository.
