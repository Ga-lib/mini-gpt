# Learning notes

## Step 1: the data

**What we did.** We collected old Bengali books from Bengali Wikisource. A script downloads them, removes things that are not part of the story (page numbers, menus) and joins them into `data/input.txt`. It has 1,219,740 characters and 95 different characters.

**Why it matters.** The model learns only from this text. It has one job: look at the text so far and guess the next character. Clean text gives clean guesses. Website menus in the data would show up in the model's writing.

**Why these books.** The authors died more than 60 years ago, so the books are in the public domain. We wrote down every source in `data/SOURCES.md`, so anyone can check.

**What a "character" is.** It is one Unicode code point. `কি` looks like one letter but it is two characters: `ক` and `ি`. So the model has to learn which vowel sign can follow which consonant.

**Say it in an interview.** "I built a corpus of about 1.2 million characters from public domain Bengali novels and stories on Wikisource, with a script so it can be rebuilt."

**Questions**
1. Why do we remove page numbers and menus before training?
2. How many characters is `কি`, and why does that matter for the model?
