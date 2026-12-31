# Decisions

- 2026-12-29: Text comes from Bengali Wikisource. It has old books whose authors died more than 60 years ago.
- 2026-12-29: Books by Bankim Chandra, Rabindranath Tagore and Sarat Chandra.
- 2026-12-29: GitHub Actions downloads the text, so the data can be rebuilt without a PC.
- 2026-12-29: Validation is every 10th chunk of the text, not the last 10%. The last 10% is only one author.
- 2026-12-29: Keep the checkpoint with the best validation loss, because a small dataset overfits.
- 2026-12-29: The demo runs in our own JavaScript, not a ready-made runtime. It is a small download and easy to explain.
- 2026-12-29: Weights are int8 with one scale per row. The full model becomes 10.9 MB.
- 2026-12-29: The demo starts with the small GPT, then changes to the full one after Kaggle.
- 2026-12-29: Train in normal 32-bit numbers. The first Kaggle run used 16-bit without loss scaling and became unstable after step 1,000.
- 2026-12-31: The demo now runs the full GPT. It rests every 30 ms while it reads or writes, so the page never freezes and Stop always works.
- 2026-12-31: Tried adding four sums at once in the demo's matrix code. It was slower (25 ms against 16 ms per character), so the simple loop stays.
