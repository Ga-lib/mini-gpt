# mini-gpt

A small GPT built from scratch in PyTorch. It learns from old Bengali books and writes Bengali one character at a time. It follows Andrej Karpathy's "Let's build GPT", with Bengali text, tests and a browser demo in plain JavaScript.

**[Try the demo](https://ga-lib.github.io/mini-gpt/)**. It runs on your phone or computer.

**Status:** the small model is trained. The full model (10.8 million parameters) will be trained on a free Kaggle GPU.

## Results so far

| Model | Parameters | Validation loss | Training time |
|---|---|---|---|
| Blind guess (95 characters) | 0 | 4.55 | - |
| Bigram baseline | 9,025 | 2.53 | 12 s on CPU |
| Small GPT | 832,607 | **1.54** | 31 min on 2 CPU cores |
| Full GPT | 10,811,999 | not trained yet | - |

Lower loss is better. Loss curves, settings and samples are in [`results/`](results).

Real output from the small GPT:

> বিমলা কহিলেন, “আপন আসিয়াছি, ইংরেজ জানিতে হইবে?”

## How it works

1. **Data:** 1,219,740 characters from five public domain books. See [`data/SOURCES.md`](data/SOURCES.md).
2. **Tokenizer:** each of the 95 different characters gets a number.
3. **Model:** token and position embeddings, transformer blocks (causal self-attention and a feed-forward layer), then a score for each possible next character. The attention is written by hand in [`model.py`](model.py).
4. **Training:** AdamW, dropout, and the checkpoint with the best validation loss is kept.
5. **Demo:** weights are stored as int8, and [`demo/gpt.js`](demo/gpt.js) runs the model with a KV cache. A check compares it with PyTorch.

## Run it

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
python train.py --model bigram --block-size 64 --lr 1e-2
python train.py --model gpt            # needs a GPU
python export.py results/gpt           # writes the demo model
node demo/check.mjs                    # JavaScript against PyTorch
python -m http.server -d demo          # open http://localhost:8000
```

The small GPT:

```bash
python train.py --model gpt --name gpt-small --steps 6000 --eval-every 500 --batch-size 32 \
  --block-size 128 --n-layer 4 --n-head 4 --n-embd 128 --dropout 0.1 --lr 1e-3
```

To train the full model for free, open [`notebooks/train.ipynb`](notebooks/train.ipynb) in Kaggle with a T4 GPU.

## Limits

- It learned spelling and style, not facts. Sentences look like Bengali but do not make sense together.
- It writes in the style of old novels, and mixes characters from different books.
- Some words are not real words.
- 1.2 million characters is a very small dataset.

Lessons for each step are in [`docs/learning.md`](docs/learning.md).

The book text comes from Bengali Wikisource (CC BY-SA 4.0). The books are in the public domain.
