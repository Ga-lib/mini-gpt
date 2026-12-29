# Learning notes

## Step 1: the data

**What we did.** We collected old Bengali books from Bengali Wikisource. A script downloads them, removes things that are not part of the story (page numbers, menus) and joins them into `data/input.txt`. It has 1,219,740 characters and 95 different characters.

**Why it matters.** The model learns only from this text. It has one job: look at the text so far and guess the next character. Clean text gives clean guesses. Website menus in the data would show up in the model's writing.

**Why these books.** The authors died more than 60 years ago, so the books are in the public domain. We wrote down every source in `data/SOURCES.md`, so anyone can check.

**What a "character" is.** It is one Unicode code point. `কি` looks like one letter but it is two characters: `ক` and `ি`. So the model has to learn which vowel sign can follow which consonant.

**Say it in an interview.** "I built a corpus of about 1.2 million characters from public domain Bengali novels and stories on Wikisource, with a script so it can be rebuilt."

**Questions**
1. Why do we remove page numbers and menus before training?
   *Answer: the model copies the patterns it sees. If menus are in the text, it learns to write menus.*
2. How many characters is `কি`, and why does that matter for the model?
   *Answer: two, `ক` and `ি`. The model must learn that a vowel sign comes after a consonant, never at the start of a word.*

## Step 2: tokenizer and baseline

**Tokenizer.** A model works with numbers, not letters. We give each of the 95 characters its own number. `encode` turns text into numbers and `decode` turns them back. The test checks that all 1.2 million characters come back the same.

**Training and validation.** We hide 10% of the text from the model and test on it. This shows if the model learned the language or only memorised the books. We hide every 10th chunk, so the test has all the books. If we hid only the last 10%, the test would be one author.

**Bigram baseline.** The simplest model. It looks at one character and guesses the next one. It is a table of 95 x 95 = 9,025 numbers. It cannot remember anything older.

**Loss.** Loss says how surprised the model is by the real next character. Lower is better. A blind guess among 95 characters gives ln(95) = 4.55. Our bigram gets 2.53.

**Why have a baseline?** It gives a number to beat. If the GPT was not better than 2.53, all its extra parts would be useless.

**Questions**
1. Why do we test on text the model has never seen?
   *Answer: to check that it learned the language and did not only memorise the books.*
2. What can the bigram model not do?
   *Answer: look back further than one character, so it cannot spell long words.*

## Step 3: attention and transformer blocks

**The problem.** To guess the next character, the model should look at older characters and pick the useful ones.

**Attention.** Each character makes three small lists of numbers:
- **Query:** what am I looking for?
- **Key:** what do I have?
- **Value:** what will I share?

We compare a query with every key. A good match gets a high score. Softmax turns the scores into weights that add up to 1. The result is a weighted mix of the values.

**Why divide by the square root of the head size?** Without it the scores get big, softmax puts almost everything on one character, and learning gets slow.

**The mask.** In training the model must not see the answer. The mask hides all future characters. A test changes the future and checks that the past does not change.

**Many heads.** Several attentions run side by side. Each can look for a different thing.

**A block** is attention (collect information) and then a feed-forward layer (work on it).
- **Residual connection:** add the input back to the output, so deep models can still learn.
- **Layer norm:** keeps the numbers in a steady range.

**Position.** Attention does not know the order of characters. So we add a position number to each one.

**Say it in an interview.** "I wrote the attention myself: query, key, value, scaled dot product and a causal mask. I tested that changing future characters does not change earlier outputs."

**Questions**
1. What happens if we remove the mask?
   *Answer: the model sees the next character in training, so loss gets very low, but it cannot write new text.*
2. Why do we need position embeddings?
   *Answer: attention alone does not know which character came first.*

## Steps 4 and 6: training and the browser demo

**One training step.** Take random pieces of text, guess every next character, measure the loss, find how each parameter should change (backpropagation), and change it a little (AdamW). Repeat thousands of times.

**Overfitting.** If training loss keeps falling and validation loss goes up, the model is memorising. We save the model with the best validation loss, not the last one. Dropout also helps: it switches off random parts during training.

**Making it small.** Each parameter normally takes 4 bytes. We store it in 1 byte (int8) with a scale for each row. The file gets about 4 times smaller.

**Browser version.** `demo/gpt.js` is the same model in plain JavaScript. It keeps old keys and values (a KV cache), so it does not repeat work for each new character. `demo/check.mjs` compares its answers with PyTorch.

**Temperature.** Low gives safe, repeated words. High gives more surprise and more mistakes.

**Questions**
1. How do you know when the model is overfitting?
   *Answer: training loss goes down but validation loss goes up.*
2. What does the KV cache save?
   *Answer: we do not calculate the keys and values of old characters again.*

## Step 5: reading the results

**The numbers.** The full GPT has 10,811,999 parameters. It trained for 39 minutes on one Tesla T4. Its best validation loss is 1.43, against 1.54 for the small GPT and 2.53 for the bigram.

**What does 1.43 mean?** e to the power 1.43 is about 4.2. The model is as unsure as if it was choosing between about 4 characters. The bigram chooses between about 12.6, and a blind guess between 95.

**Overfitting, seen for real.** Until step 3,750 both losses fell. After that training loss fell from 1.20 to 1.09, but validation loss rose from 1.43 to 1.47. The model was starting to memorise. We kept the model from step 3,750.

**The 16-bit bug.** 16-bit numbers are faster, but very small gradients turn into zero. The normal fix is loss scaling: make the loss bigger before backpropagation, then shrink the gradients again. I left that out. Validation loss fell to 1.79 and then jumped to 2.43. I changed only the number format back to 32-bit, with the same seed and settings, and the problem was gone. It was slower: 39 minutes, not 14.

**Say it in an interview.** "My loss went up after 1,000 steps. I suspected 16-bit training without loss scaling, so I changed only that and trained again. The loss went down to 1.43."

**Questions**
1. The model has 10.8 million parameters and the text has 1.2 million characters. What is the danger?
   *Answer: overfitting. The model has enough room to memorise the text.*
2. Why change only one thing when you test a bug?
   *Answer: if two things change, you do not know which one fixed it.*
