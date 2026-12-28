"""Runs the real Claude client against a small local server instead of the real API.

It checks what the agent sends: the rules below make the real Claude Opus 5.6 API return
an error 400. It cannot check how good Claude's plans and answers are.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver

from research_agent.cli import ask, explain
from research_agent.graph import build_graph
from research_agent.model import RESEARCHER, ResearchModel


@tool
def web_search(query: str) -> dict:
    """Fake web search."""
    return {"results": [{"title": "Page", "url": f"https://web/{query}", "text": "t", "kind": "web"}],
            "notice": ""}


class FakeClaude(BaseHTTPRequestHandler):
    requests: list = []
    failure = None  # set to (status, body) to make every request fail
    refuse_answer = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(body)
        status, reply = self.failure or (200, self.reply(body))
        data = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def reply(self, body):
        number = len(self.requests)
        thinking = {"type": "thinking", "thinking": "", "signature": f"signature-{number}"}
        stop = "end_turn"
        if schema := body.get("output_config", {}).get("format"):
            is_plan = "route" in schema["schema"]["properties"]
            reviews = sum("gaps" in json.dumps(r.get("output_config", {})) for r in self.requests)
            text = ({"quote": "", "route": "research", "sub_questions": ["a", "b"]} if is_plan
                    else {"gaps": ["missing point"] if reviews == 1 else []})
            content = [{"type": "text", "text": json.dumps(text)}]
        elif "tools" in body:
            if body["messages"][-1]["content"][-1:] and "tool_result" in str(body["messages"][-1]):
                content = [{"type": "text", "text": "done"}]
            else:
                stop = "tool_use"
                content = [{"type": "tool_use", "id": f"call-{number}", "name": "web_search",
                            "input": {"query": f"query {number}"}}]
        elif self.refuse_answer:
            stop, content = "refusal", []
        else:
            content = [{"type": "text", "text": "The answer [1]."}]
        return {"id": f"msg_{number}", "type": "message", "role": "assistant",
                "model": body["model"], "content": [thinking, *content], "stop_reason": stop,
                "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}

    def log_message(self, *args):
        pass


@pytest.fixture
def claude(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeClaude)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("RESEARCH_MODEL", "anthropic:claude-opus-5-6")
    monkeypatch.setattr(FakeClaude, "requests", [])
    monkeypatch.setattr(FakeClaude, "failure", None)
    monkeypatch.setattr(FakeClaude, "refuse_answer", False)
    yield FakeClaude
    server.shutdown()
    server.server_close()


def run(questions, tmp_path):
    """Ask each question with a fresh connection and graph, as after a restart."""
    results = []
    for question in questions:
        with SqliteSaver.from_conn_string(str(tmp_path / "db.sqlite")) as saver:
            graph = build_graph(ResearchModel([web_search]), [web_search], saver)
            results.append(ask(graph, "t", question))
            answer = graph.get_state({"configurable": {"thread_id": "t"}}).values["messages"][-1]
    return results, answer.text


def test_requests_follow_the_rules_of_claude_opus_5_6(claude, tmp_path):
    results, answer = run(["first question", "second question"], tmp_path)
    assert results == [True, True]
    assert "The answer [1]." in answer and "[1] Page - https://web/" in answer
    for body in claude.requests:
        assert body["model"] == "claude-opus-5-6"
        assert body["output_config"]["effort"] == "medium"
        assert body["thinking"]["type"] == "adaptive"
        assert body.get("tool_choice", {"type": "auto"})["type"] == "auto"
        assert not {"temperature", "top_p", "top_k"} & body.keys()


def test_reasoning_blocks_go_back_only_to_the_researcher_and_unchanged(claude, tmp_path):
    run(["first question"], tmp_path)
    research = [b for b in claude.requests if "tools" in b]
    others = [b for b in claude.requests if "tools" not in b]
    assert all("signature" not in json.dumps(b["messages"]) for b in others)
    assert all(RESEARCHER in json.dumps(b["system"], ensure_ascii=False).replace('\\"', '"')
               .replace("\\n", "\n") for b in research)

    # Each request must repeat the one before it exactly and only add to the end.
    assert len(research) == 4  # search, done, then the same again for the gap
    for before, after in zip(research, research[1:]):
        assert after["messages"][:len(before["messages"])] == before["messages"]
    assert json.dumps(research[-1]["messages"]).count('"signature"') == 3


def test_earlier_answers_go_back_to_claude_without_their_source_list(claude, tmp_path):
    """Otherwise Claude copies the pattern and writes a source list of its own."""
    run(["first question", "second question"], tmp_path)
    plans = [b for b in claude.requests if "sub_questions" in json.dumps(b["output_config"])]
    second = json.dumps(plans[1]["messages"])
    assert "User: first question" in second and "Assistant: The answer [1]." in second
    assert "[1] Page - https://web/" not in second


def test_a_refused_answer_is_reported_and_the_conversation_continues(claude, tmp_path):
    claude.refuse_answer = True
    results, answer = run(["first question"], tmp_path)
    assert results == [True] and "The model declined this request." in answer


@pytest.mark.parametrize("status, kind, expected", [
    (401, "authentication_error", "valid API key"),
    (400, "invalid_request_error", "credit balance"),
])
def test_api_errors_are_explained_without_a_traceback(claude, tmp_path, capsys, status, kind,
                                                      expected):
    claude.failure = (status, {"type": "error", "error": {
        "type": kind, "message": "Your credit balance is too low"}})
    results, _ = run(["first question"], tmp_path)
    assert results == [False]
    assert expected in capsys.readouterr().out


@pytest.mark.parametrize("setup", ["no key", "blank key", "broken sign-in"])
def test_a_missing_key_is_explained(monkeypatch, tmp_path, setup):
    monkeypatch.setenv("RESEARCH_MODEL", "anthropic:claude-opus-5-6")
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    for name in ("APPDATA", "HOME", "USERPROFILE"):  # ignore any sign-in saved on this machine
        monkeypatch.setenv(name, str(tmp_path))
    if setup == "blank key":  # .env.example copied but not filled in
        monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    if setup == "broken sign-in":
        monkeypatch.setenv("ANTHROPIC_PROFILE", "does-not-exist")
    with pytest.raises(Exception) as caught:
        ResearchModel([web_search]).research([("user", "hi")])
    assert "valid API key" in explain(caught.value)
