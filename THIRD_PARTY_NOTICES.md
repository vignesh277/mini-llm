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
- **Keller Jordan / Moonshot AI — Muon optimizer (MIT License / arXiv:2502.16982):** Optional orthogonalized 2D matrix optimizer experiment in `src/minillm/train.py`.
