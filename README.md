# Research assistant agent

A command-line assistant that researches a question for you. It breaks the question into smaller ones, searches the web
and a folder of documents, checks whether anything is still missing, and writes an answer with numbered sources. You can
close it and pick the conversation up later. It's built with [LangGraph](https://langchain-ai.github.io/langgraph/) and
Gemini 3.5 Flash-Lite.

![How a question moves through the graph](docs/architecture.png)

## Set up

You need Python 3.11 or newer.

```
python -m venv .venv
.venv\Scripts\activate            # macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and paste a Gemini key after `GOOGLE_API_KEY=`. You can get a free key from
[Google AI Studio](https://aistudio.google.com/apikey). Google may use what you send on the free tier to improve its
products, so keep anything private out of your questions and documents.

If you don't have a key, add `--offline` to any chat or demo command below.

To use a different model, put its name in `RESEARCH_MODEL` in `.env`. You can list several, separated by commas, and the
later ones are backups. For Claude, use `anthropic:claude-opus-5-6` and fill in `ANTHROPIC_API_KEY`. Claude is paid.

## Run

```
python -m research_agent                              # chat
python -m research_agent --thread batteries           # start or continue a named conversation
python -m research_agent "What is hybrid search?"     # one question
python -m research_agent --offline                    # no model and no key
python demo.py                                        # the demo; also takes --offline
python -m pytest                                      # the tests; no key or network needed
```

The first start can take 10 to 20 seconds while the libraries load.

Offline mode swaps the model for simple word-matching rules. The graph, tools, memory and error handling all still run,
but the answers are just sentences copied from the sources.

The four files in `documents/` are sample notes. Add your own `.md` or `.txt` files there to search them.

## Where things are

| File | What it does |
| --- | --- |
| `research_agent/graph.py` | Connects the nodes. Start here. |
| `research_agent/nodes.py` | The five nodes, the four conditional edges, and the citation check |
| `research_agent/state.py` | The state, and how sources are numbered |
| `research_agent/tools.py` | The two tools: `web_search` and `search_documents` |
| `research_agent/model.py` | The prompts and the calls to the model |
| `research_agent/offline.py` | The rule-based stand-in |
| `research_agent/cli.py` | The command line |

## How it meets the brief

| Requirement | Where |
| --- | --- |
| Two tools | `web_search` and `search_documents`, chosen by the model through tool calling |
| At least three nodes | planner, researcher, tools, reviewer, responder |
| Conditional edges based on decisions | `after_planner`, `after_researcher`, `after_tools`, `after_reviewer` in `nodes.py` |
| State kept across turns and restarts | LangGraph's SQLite checkpointer, one thread id per conversation |
| Sources | Numbered in `state.py`; `check_citations` removes any citation that matches no source |
| Errors handled | See below |

## When something goes wrong

| Problem | What happens |
| --- | --- |
| Web search fails | It asks again, then tries Wikipedia, then carries on with the documents. The answer says so if it had to do either. |
| No sources are found | It says it couldn't answer. It doesn't fall back on what the model remembers. |
| The model asks for a missing tool or sends bad arguments | The model gets the error back and can try again. |
| The model returns an unusable plan or review | It uses a safe default and keeps going. |
| The model is overloaded, too slow or withdrawn | It switches to the backup, Gemini 3.1 Flash-Lite, and shows that it did. It goes back to the first model after a minute. |
| The key is missing, a limit is reached, or the model cannot be reached | You get a short explanation, and your conversation is still saved. |

## Limits

- It reads the summaries in the search results and never opens the full pages.
- The citation check proves that a source exists. It can't tell whether the source supports the sentence, so check
  important claims yourself.
- Gemini's free tier allowed 15 requests a minute when this was built, and one question takes about 5 to 10. If you ask
  several in a row, expect to see the backup model step in.
- Web search is free and needs no key, but it can be slow or blocked. A paid search service would be more dependable.
