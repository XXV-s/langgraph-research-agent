# Research assistant agent

Ask it a research question. It plans the question, searches the web and a folder of documents, checks for gaps, and
answers with numbered sources. It remembers each conversation, even after you close it. Built with
[LangGraph](https://langchain-ai.github.io/langgraph/) and Gemini 3.5 Flash-Lite.

![How a question moves through the graph](docs/architecture.png)

## Set up

You need Python 3.11 or newer.

```
python -m venv .venv
.venv\Scripts\activate            # macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and paste a Gemini key after `GOOGLE_API_KEY=`. Keys are free from
[Google AI Studio](https://aistudio.google.com/apikey). Google may use free-tier content to improve its products, so
keep private material out of your questions and documents.

To run without a key, add `--offline` to any chat or demo command below.

**Using another model:** put its name in `RESEARCH_MODEL` in `.env`, or several names separated by commas to have
backups. For Claude, use `anthropic:claude-opus-5-6` and fill in `ANTHROPIC_API_KEY`. Claude is a paid service.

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

**Offline mode** replaces the model with simple word-matching rules. The graph, tools, memory and error handling run
for real, but answers are only sentences copied from the sources.

To search your own documents, put `.md` or `.txt` files in `documents/`. The four files there are sample notes.

## Where things are

| File | What it does |
| --- | --- |
| `research_agent/graph.py` | Wires the nodes together. Start here. |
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
| Web search fails | It tries a second time, then Wikipedia, then carries on with the documents. The answer says so. |
| No sources are found | It says it could not answer, rather than answering from memory. |
| The model asks for a missing tool or sends bad arguments | The model gets the error back and can try again. |
| The model returns an unusable plan or review | A safe default is used and the question continues. |
| The model is overloaded, too slow or withdrawn | It switches to the backup, Gemini 3.1 Flash-Lite, and shows that it did. |
| The key is missing, a limit is reached, or the model cannot be reached | You get a short explanation, and the conversation is kept. |

## Limits

- Web evidence comes from search result summaries, not full pages.
- The citation check proves that a source exists, not that it supports the sentence. Check important claims yourself.
- Free web search can be slow or blocked. It needs no key, but it is not as dependable as a paid search service.
