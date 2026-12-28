# Retrieval methods

Sample note written for this project. Replace the files in this folder with your own.

## Keyword search

BM25 is the standard keyword ranking formula. It rewards passages that contain the query's rarer words and corrects
for passage length. It is fast, needs no training, and is strong on exact terms such as product codes and names. It
misses passages that say the same thing in different words.

## Vector search

Vector search turns text into lists of numbers called embeddings, so that passages with similar meaning sit close
together. It finds paraphrases that keyword search misses, but can rank a loosely related passage above an exact
match. Dense Passage Retrieval (Karpukhin and colleagues, 2020, arXiv 2004.04906) is an early influential example.

## Hybrid search

Hybrid search runs both and merges the two rankings, often with reciprocal rank fusion, which scores each passage by
its position in each list. It is a sensible default when queries mix exact terms and natural language.
