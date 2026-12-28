"""Runs the real Gemini client against a small local server instead of the real API.

It checks what the agent sends and how it handles Gemini's own kinds of failure. It cannot
check how good Gemini's plans and answers are.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver

from research_agent import model
from research_agent.cli import ask, explain, make_model
from research_agent.graph import build_graph
from research_agent.model import ResearchModel


@tool
def web_search(query: str) -> dict:
    """Fake web search."""
    return {"results": [{"title": "Page", "url": f"https://web/{query}", "text": "t", "kind": "web"}],
            "notice": ""}


class FakeGemini(BaseHTTPRequestHandler):
    requests: list = []
    failure = None  # set to (status, body) to make every request fail
    unavailable: dict = {}  # model name -> an error status, "hangs", or a list to use up in turn
    answer_finish = "STOP"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append((self.path, body))
        trouble = next((t for name, t in self.unavailable.items() if name + ":" in self.path), None)
        if isinstance(trouble, list):
            trouble = trouble.pop(0) if trouble else None
        if trouble == "hangs":
            time.sleep(3)
            return
        if trouble:
            self.failure = (trouble, {"error": {"code": trouble, "status": "X", "message": "busy"}})
        status, reply = self.failure or (200, self.reply(body))
        data = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def reply(self, body):
        settings, finish = json.dumps(body.get("generationConfig", {})), "STOP"
        if "sub_questions" in settings:
            parts = [{"text": json.dumps({"quote": "", "route": "research", "sub_questions": ["a"]})}]
        elif "gaps" in settings:
            reviews = sum("gaps" in json.dumps(b.get("generationConfig", {}))
                          for _, b in self.requests)
            parts = [{"text": json.dumps({"gaps": ["missing point"] if reviews == 1 else []})}]
        elif "tools" in body:
            if "functionResponse" in json.dumps(body["contents"][-1]):
                parts = [{"text": "done"}]
            else:
                number = len(self.requests)
                parts = [{"functionCall": {"name": "web_search", "args": {"query": f"q{number}"}},
                          "thoughtSignature": "c2lnbmF0dXJl"}]  # base64, as Gemini sends it
        else:
            finish = self.answer_finish
            parts = [{"text": "The answer [1]."}] if finish == "STOP" else []
        return {"candidates": [{"content": {"role": "model", "parts": parts},
                                "finishReason": finish, "index": 0}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1,
                                  "totalTokenCount": 2}}

    def log_message(self, *args):
        pass


@pytest.fixture
def gemini(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGemini)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("RESEARCH_MODEL", raising=False)  # Gemini is the default
    monkeypatch.setattr(FakeGemini, "requests", [])
    monkeypatch.setattr(FakeGemini, "failure", None)
    monkeypatch.setattr(FakeGemini, "unavailable", {})
    monkeypatch.setattr(FakeGemini, "answer_finish", "STOP")
    yield FakeGemini
    server.shutdown()
    server.server_close()


def run(tmp_path, question="first question"):
    with SqliteSaver.from_conn_string(str(tmp_path / "db.sqlite")) as saver:
        graph = build_graph(ResearchModel([web_search]), [web_search], saver)
        worked = ask(graph, "t", question)
        messages = graph.get_state({"configurable": {"thread_id": "t"}}).values["messages"]
    return worked, messages[-1].text


def test_a_question_runs_end_to_end_on_the_default_model(gemini, tmp_path):
    worked, answer = run(tmp_path)
    assert worked and "The answer [1]." in answer and "[1] Page - https://web/" in answer
    assert all("gemini-3.5-flash-lite:generateContent" in path for path, _ in gemini.requests)


@pytest.mark.parametrize("trouble", [503, 429, 404, "hangs"])
def test_an_unavailable_model_is_replaced_by_the_backup(gemini, tmp_path, monkeypatch, capsys,
                                                        trouble):
    """Seen live: a busy model answered 503 or not at all, and the program appeared frozen."""
    monkeypatch.setattr(model, "PATIENCE", 0.5)
    gemini.unavailable = {"gemini-3.5-flash-lite": trouble}
    worked, answer = run(tmp_path)
    assert worked and "The answer [1]." in answer
    assert "gemini-3.5-flash-lite is unavailable, using gemini-3.1-flash-lite" in capsys.readouterr().out
    # It is tried once and then left alone for a while, not waited for at every step.
    assert sum("gemini-3.5-flash-lite:" in path for path, _ in gemini.requests) == 1


def test_a_model_that_was_only_busy_for_a_moment_is_tried_again(gemini, tmp_path, monkeypatch):
    """Seen live: the first model gave one 503, and the program then froze on a slow backup."""
    monkeypatch.setattr(model, "PATIENCE", 0.5)
    monkeypatch.setattr(model, "PAUSE", 0, raising=False)
    gemini.unavailable = {"gemini-3.5-flash-lite": [503], "gemini-3.1-flash-lite": "hangs"}
    worked, answer = run(tmp_path)
    assert worked and "The answer [1]." in answer


def test_the_first_choice_is_used_again_after_its_rest(gemini, tmp_path, monkeypatch):
    monkeypatch.setattr(model, "REST", 0, raising=False)
    gemini.unavailable = {"gemini-3.5-flash-lite": [503]}
    worked, _ = run(tmp_path)
    assert worked
    assert sum("gemini-3.1-flash-lite:" in path for path, _ in gemini.requests) <= 1
    assert "gemini-3.5-flash-lite:" in gemini.requests[-1][0]


@pytest.mark.parametrize("trouble", [503, "hangs"])
def test_when_every_model_is_busy_the_user_is_told(gemini, tmp_path, monkeypatch, capsys, trouble):
    monkeypatch.setattr(model, "PATIENCE", 0.5)
    monkeypatch.setattr(model, "PAUSE", 0, raising=False)
    gemini.unavailable = {"gemini-3.5-flash-lite": trouble, "gemini-3.1-flash-lite": trouble}
    worked, _ = run(tmp_path)
    assert not worked and "overloaded" in capsys.readouterr().out


def test_reasoning_signatures_go_back_only_to_the_researcher(gemini, tmp_path):
    """Gemini signs its tool calls and expects the signature back with the same call."""
    run(tmp_path)
    research = [body["contents"] for _, body in gemini.requests if "tools" in body]
    others = [body["contents"] for _, body in gemini.requests if "tools" not in body]
    assert all("thoughtSignature" not in json.dumps(contents) for contents in others)
    assert len(research) == 4  # search, done, then the same again for the gap
    for before, after in zip(research, research[1:]):
        assert after[:len(before)] == before
    assert json.dumps(research[-1]).count("c2lnbmF0dXJl") == 2


@pytest.mark.parametrize("finish, expected", [
    ("SAFETY", "declined this request"),
    ("RECITATION", "declined this request"),
    ("MAX_TOKENS", "cut off"),
    ("MALFORMED_RESPONSE", "not usable"),
])
def test_an_answer_gemini_did_not_finish_is_reported(gemini, tmp_path, finish, expected):
    gemini.answer_finish = finish
    worked, answer = run(tmp_path)
    assert worked and expected in answer


@pytest.mark.parametrize("status, name, message, expected", [
    # Gemini reports a wrong key as an ordinary bad request.
    (400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key.", "Put it in the .env file"),
    (403, "PERMISSION_DENIED", "This project is not allowed.", "This project is not allowed"),
])
def test_gemini_errors_are_explained(gemini, tmp_path, capsys, status, name, message, expected):
    gemini.failure = (status, {"error": {"code": status, "status": name, "message": message}})
    worked, _ = run(tmp_path)
    assert not worked
    assert expected in capsys.readouterr().out


def test_hitting_the_free_limit_is_explained():
    # Checked directly: the client really waits and retries for half a minute before giving up.
    assert "free allowance" in explain(ModelRateLimitError("Quota exceeded."))


@pytest.mark.parametrize("blank", [False, True])  # blank: .env.example copied, not filled in
def test_starting_without_a_key_explains_what_to_do(monkeypatch, blank):
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "RESEARCH_MODEL"):
        monkeypatch.delenv(name, raising=False)
    if blank:
        monkeypatch.setenv("GOOGLE_API_KEY", "")
    with pytest.raises(SystemExit) as stopped:
        make_model(offline=False)
    assert "valid API key" in str(stopped.value)
