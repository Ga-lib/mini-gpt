# Plan

Goal: a small GPT that writes Bengali one character at a time. Built from scratch, trained for free, and simple enough to explain.

| Step | What | Done when |
|---|---|---|
| 1 | Get public domain Bengali text and record its source | `data/input.txt` has at least 500,000 characters and `data/SOURCES.md` lists every book |
| 2 | Character tokenizer and bigram baseline | Encode then decode returns the same text. Baseline validation loss is recorded |
| 3 | Self-attention, multi-head attention, transformer blocks (plain PyTorch) | Shape and "no looking ahead" tests pass. A short run beats the baseline |
| 4 | Train on a free Kaggle GPU | A checkpoint and a loss log are saved |
| 5 | Record results | Loss, parameter count, training time and real samples are written down |
| 6 | Export the model and build a browser demo on GitHub Pages | The page writes Bengali on a phone. If the model is too big, the reason is recorded |
| 7 | README | How it works, results and limits |

After each step: a simple lesson goes into `docs/learning.md`, with two questions.

Rules: free tools only, no ready-made model libraries, no passwords or keys in the repo.
