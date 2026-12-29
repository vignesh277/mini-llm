# Third-Party Notices & Attributions

This repository's original source code, notebooks, and study notes are released under the [MIT License](LICENSE).
Several educational components are inspired by or structurally adapted from permissively licensed open-source projects, whose copyright and license notices are preserved below.

---

## Andrej Karpathy — `micrograd` (MIT License)

Stage 1's pure-Python scalar autograd engine (`src/stage1/autograd.py` and `notebooks/01_how_neural_nets_learn.ipynb`) is structurally adapted from Andrej Karpathy's `micrograd` (`Value`, `_prev`, `_op`, `_backward`, topological backward pass).

```text
MIT License

Copyright (c) 2020 Andrej Karpathy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Additional Educational Inspirations (Clean-Room Implementations)

- **Andrej Karpathy — `makemore`, `minbpe`, `nanoGPT`, `nanochat` (MIT License):** Pedagogical structure for Bigram LM, byte-level BPE reference verification, single-GPU PyTorch training loops, and full-stack tokenizer-to-chat pipeline design.
- **Research papers (algorithms, not code):** model components (RoPE, GQA, SwiGLU, RMSNorm, QK-Norm, WSD, etc.) are implemented from the published descriptions cited in `research/README.md`. No paper text, figures, or PDFs are redistributed; `research/` holds short citations and our own summaries only.

---

## Keller Jordan — `Muon` (MIT License)

The optional Muon optimizer (`src/minillm/training/optimizer.py`: Nesterov momentum plus quintic Newton-Schulz orthogonalization with coefficients `3.4445, -4.7750, 2.0315`) follows Keller Jordan's reference implementation (https://github.com/KellerJordan/Muon). The `0.2 * sqrt(max(A, B))` update scaling follows Moonshot AI's paper *Muon is Scalable for LLM Training* (arXiv:2502.16982).

```text
MIT License

Copyright (c) 2024 Keller Jordan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
