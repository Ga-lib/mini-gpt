# Known issues

- 6 of the 11 book titles were not found or were too short, so they are left out (listed in `data/SOURCES.md`). 5 books are enough for now.
- Chapters inside a book may not be in reading order, because pages are sorted by title. This matters little for a character model.
- A few words split at the end of a printed line are still split.
- The mix of old (sadhu) and newer spoken Bengali means the model's style may jump between them.
- Wikisource text is typed or scanned by volunteers and can have mistakes.
- Kaggle asks for phone verification before it gives a GPU or internet access.
- The full model is not trained yet. The first Kaggle run was unstable, so its model is not used: validation loss fell to 1.79 at step 1,000, then went up to 2.43. The likely cause is 16-bit training without loss scaling. It now trains in 32-bit.
