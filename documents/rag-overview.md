# RAG overview

Sample note written for this project. Replace the files in this folder with your own.

## What it is

Retrieval-augmented generation (RAG) lets a language model look things up before it answers. A search step finds
passages related to the question, those passages are placed in the prompt, and the model writes an answer based on
them. The name comes from a 2020 paper by Lewis and colleagues, "Retrieval-Augmented Generation for
Knowledge-Intensive NLP Tasks" (arXiv 2005.11401).

## Why use it

A model's own knowledge stops at its training date and cannot include private documents. RAG adds current or private
information without retraining the model. Because the passages are known, the answer can cite them and a reader can
check them.

## Typical steps

Documents are split into chunks and indexed once. For each question the system retrieves the best chunks, sometimes
reorders them with a second, more careful model, and then generates the answer. Most quality problems come from the
retrieval step: if the right passage is not found, the model cannot use it.
