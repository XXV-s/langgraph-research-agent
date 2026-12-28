# Evaluating RAG systems

Sample note written for this project. Replace the files in this folder with your own.

## Evaluate the two halves separately

Measure retrieval and generation on their own, because a bad answer can come from either. For retrieval, check
whether the passage that holds the answer was found: recall at k is the share of questions where it appears in the
top k results. For generation, check the answer against the passages it was given.

## Faithfulness and relevance

Faithfulness asks whether every claim in the answer is supported by the retrieved passages. Answer relevance asks
whether the answer addresses the question. The RAGAS framework (Es and colleagues, 2023, arXiv 2309.15217) scores
both automatically using a language model as the judge.

## Practical advice

Start with 50 to 100 real questions with known answers. Automatic scores are useful for comparing two versions of a
system, but a language model judge makes mistakes, so check a sample by hand.

## Position in the prompt matters

Models can overlook information placed in the middle of a long prompt (Liu and colleagues, 2023, "Lost in the
Middle", arXiv 2307.03172). Fewer, better passages often beat more passages.
