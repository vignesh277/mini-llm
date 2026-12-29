# V2 research library audit

## What was built
- Checked all 30 core PDFs and added an optional seven-paper reading list in research/README.md.
- Downloaded the supplement locally. Git ignores the PDFs.

## Why
- Cover single-GPU training, architecture experiments, data, optimization and evaluation while preserving the original syllabus.

## Key interfaces
- python3 research/download_papers.py keeps the existing 30-paper selection.
- python3 research/download_papers.py --v2 selects only the supplement.

## Verification
- First supplement fetch downloaded seven files with zero failures.
- Repeated commands skipped 30 and seven files respectively with zero failures.
- pdfinfo and first-page text checks matched 36 arXiv identifiers and the GPT-2 title against the manifest and reading list.
- git diff --check passed. This was a library audit, not a replication of the studies.
