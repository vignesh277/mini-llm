"""
Download the 30 foundational & frontier LLM research papers into `research/`.

PDFs are intentionally excluded from Git via `.gitignore` to respect original author
copyrights and keep the repository lightweight. Run this script anytime to fetch
the papers locally directly from arXiv / OpenAI:

    python3 research/download_papers.py
    python3 research/download_papers.py --v2      # only the optional V2 supplement
    python3 research/download_papers.py --force   # re-download existing files
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

PAPERS: list[tuple[str, str]] = [
    ("01_bpe_subword_units_2015.pdf", "https://arxiv.org/pdf/1508.07909.pdf"),
    ("02_attention_is_all_you_need_2017.pdf", "https://arxiv.org/pdf/1706.03762.pdf"),
    ("03_adamw_decoupled_weight_decay_2017.pdf", "https://arxiv.org/pdf/1711.05101.pdf"),
    (
        "04_gpt2_unsupervised_multitask_2019.pdf",
        "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf",
    ),
    ("05_rmsnorm_2019.pdf", "https://arxiv.org/pdf/1910.07467.pdf"),
    ("06_swiglu_glu_variants_2020.pdf", "https://arxiv.org/pdf/2002.05202.pdf"),
    ("07_rope_roformer_2021.pdf", "https://arxiv.org/pdf/2104.09864.pdf"),
    ("08_flashattention_2022.pdf", "https://arxiv.org/pdf/2205.14135.pdf"),
    ("09_gqa_grouped_query_attention_2023.pdf", "https://arxiv.org/pdf/2305.13245.pdf"),
    ("10_llama_foundation_models_2023.pdf", "https://arxiv.org/pdf/2302.13971.pdf"),
    ("11_tinystories_2023.pdf", "https://arxiv.org/pdf/2305.07759.pdf"),
    ("12_chinchilla_scaling_laws_2022.pdf", "https://arxiv.org/pdf/2203.15556.pdf"),
    ("13_fineweb_datasets_2024.pdf", "https://arxiv.org/pdf/2406.17557.pdf"),
    ("14_instructgpt_sft_rlhf_2022.pdf", "https://arxiv.org/pdf/2203.02155.pdf"),
    ("15_lima_less_is_more_alignment_2023.pdf", "https://arxiv.org/pdf/2305.11206.pdf"),
    ("16_llama3_herd_of_models_2024.pdf", "https://arxiv.org/pdf/2407.21783.pdf"),
    ("17_deepseek_v3_2024.pdf", "https://arxiv.org/pdf/2412.19437.pdf"),
    ("18_deepseek_r1_2025.pdf", "https://arxiv.org/pdf/2501.12948.pdf"),
    ("19_smollm2_small_lm_2025.pdf", "https://arxiv.org/pdf/2502.02737.pdf"),
    ("20_gemma3_technical_report_2025.pdf", "https://arxiv.org/pdf/2503.19786.pdf"),
    ("21_qwen3_technical_report_2025.pdf", "https://arxiv.org/pdf/2505.09388.pdf"),
    ("22_deepseek_v32_sparse_attention_2025.pdf", "https://arxiv.org/pdf/2512.02556.pdf"),
    ("23_olmo3_open_model_flow_2025.pdf", "https://arxiv.org/pdf/2512.13961.pdf"),
    ("24_mhc_hyper_connections_deepseek_2026.pdf", "https://arxiv.org/pdf/2512.24880.pdf"),
    ("25_glm5_agentic_engineering_2026.pdf", "https://arxiv.org/pdf/2602.15763.pdf"),
    ("26_attention_residuals_kimi_2026.pdf", "https://arxiv.org/pdf/2603.15031.pdf"),
    ("27_mamba3_state_space_2026.pdf", "https://arxiv.org/pdf/2603.15569.pdf"),
    ("28_gemma4_technical_report_2026.pdf", "https://arxiv.org/pdf/2607.02770.pdf"),
    ("29_matryoshka_lm_suites_2026.pdf", "https://arxiv.org/pdf/2608.09703.pdf"),
    ("30_memonce_scalable_memory_2026.pdf", "https://arxiv.org/pdf/2611.27973.pdf"),
]

# Keep the original numbered reading map and default download unchanged.
V2_PAPERS = [
    ("v2_l20_edu_135m.pdf", "https://arxiv.org/pdf/2606.22189"),
    ("v2_gated_attention.pdf", "https://arxiv.org/pdf/2505.06708"),
    ("v2_anatomical_heterogeneity.pdf", "https://arxiv.org/pdf/2603.19348"),
    ("v2_canon_layers.pdf", "https://arxiv.org/pdf/2611.24963"),
    ("v2_muon.pdf", "https://arxiv.org/pdf/2502.16982"),
    ("v2_common_pile.pdf", "https://arxiv.org/pdf/2506.05209"),
    ("v2_ifeval.pdf", "https://arxiv.org/pdf/2311.07911"),
]

HEADERS = {"User-Agent": "mini-llm-study-library/1.0 (educational personal study)"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download curated LLM research PDFs.")
    parser.add_argument("--force", action="store_true", help="Re-download existing PDFs.")
    parser.add_argument("--v2", action="store_true", help="Fetch only the optional V2 supplement.")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    ok = 0
    skipped = 0
    failed: list[tuple[str, str]] = []

    papers = V2_PAPERS if args.v2 else PAPERS
    for filename, url in papers:
        dest = out_dir / filename
        if dest.exists() and not args.force:
            print(f"  SKIP {filename} (already exists)")
            skipped += 1
            continue

        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF-"):
                raise ValueError(f"Response is not a valid PDF (starts with {data[:24]!r})")
            dest.write_bytes(data)
            print(f"  OK   {filename:46s} ({len(data) / (1024 * 1024):5.2f} MB)")
            ok += 1
        except Exception as exc:
            print(f"  FAIL {filename:46s} -> {exc}")
            failed.append((filename, str(exc)))
        time.sleep(0.5)

    print(f"\nSummary: {ok} downloaded, {skipped} skipped, {len(failed)} failed.")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
