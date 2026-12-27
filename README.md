# Conditional Entropy of English

How predictable is the next letter in English if you already know the last *n* letters? This project measures it from a collection of text files, using only the Python standard library.

The result is the conditional entropy in bits per letter. Lower means more predictable.

## Run it

Put your `.txt` files in a folder called `data`, then:

```bash
python build_corpus.py
python ngram_entropy.py
python sample_from_ngram_probs.py
```

| Script | What it does | Output |
|---|---|---|
| `build_corpus.py` | Joins the text files and keeps only the letters a-z | `corpus.txt` |
| `ngram_entropy.py` | Computes the conditional entropy for n = 1 to 20 | `entropy_results.txt` |
| `sample_from_ngram_probs.py` | Computes how likely each letter is after a given context (one letter by default, set by `N`) | `ngram_1_conditional_probabilities.csv` |

## How it works

For each *n*, the script counts every *n*-letter context and the letter that follows it, then computes

H = −Σ p(context, letter) · log₂ p(letter | context)

with a small correction for the length of the corpus.

Counting is done in batches of up to 1,000,000 distinct contexts, which are saved to disk and merged afterwards.

## What I found

- Entropy falls as the context gets longer, because more context makes the next letter easier to predict.
- For large *n* it falls towards 0. That comes from the limited corpus, not from English: most long contexts appear only once, so the next letter looks certain.

## Limits and next steps

- The merged counts are still held in memory, so large values of *n* on a large corpus need a lot of RAM. Merging sorted batches from disk would fix this.
- Spaces and punctuation are removed, so the results describe letters only.
- The next step is to generate text by sampling from the probability tables.
