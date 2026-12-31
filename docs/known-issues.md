# Known issues

- 6 of the 11 book titles were not found or were too short, so they are left out (listed in `data/SOURCES.md`). 5 books are enough for now.
- Chapters inside a book may not be in reading order, because pages are sorted by title. This matters little for a character model.
- A few words split at the end of a printed line are still split.
- The mix of old (sadhu) and newer spoken Bengali means the model's style may jump between them.
- Wikisource text is typed or scanned by volunteers and can have mistakes.
- Kaggle asks for phone verification before it gives a GPU or internet access.
- The demo downloads 11 MB on the first visit, and old phones will write slowly.
- The full GPT overfits after step 3,750. More text would help most.
