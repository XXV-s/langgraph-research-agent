# RAG and fine-tuning compared

Sample note written for this project. Replace the files in this folder with your own.

## When to pick RAG

Pick RAG when the answer depends on facts that change, on private documents, or on being able to show a source.
Updating the system means updating the document index, which is quick and needs no training run.

## When to pick fine-tuning

Pick fine-tuning when the model must behave differently: a fixed output format, a house style, or a narrow task done
the same way every time. Fine-tuning is a poor way to add facts, because the model can still misremember them and
cannot say where they came from.

## Cost and upkeep

RAG costs more per question, because every prompt carries the retrieved passages. Fine-tuning costs more up front:
it needs prepared examples and a training run, and must be repeated when the material changes. Methods such as LoRA
(Hu and colleagues, 2021, arXiv 2106.09685) make training cheaper by updating only a small set of added weights.

## Using both

The two are not rivals. A common setup fine-tunes a model for tone and format and uses RAG for the facts.
