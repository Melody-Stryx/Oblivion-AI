import io
import json

import pytest

from oblivion.research import ResearchEngine, research_request


class FakeRaw(io.BytesIO):
    def read(self, size=-1, decode_content=False):
        return super().read(size)


class FakeResponse:
    def __init__(self, body, *, headers=None, url="https://example.org/page"):
        self.raw = FakeRaw(body if isinstance(body, bytes) else body.encode())
        self.headers = headers or {"Content-Type": "text/html; charset=utf-8"}
        self.encoding = "utf-8"
        self.url = url
        self.is_redirect = False

    def raise_for_status(self):
        return None

    def close(self):
        return None


class FakeSession:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.headers = {}

    def get(self, *args, **kwargs):
        return next(self.responses)


class FakeModel:
    def __init__(self):
        self.messages = None

    def complete(self, messages, **kwargs):
        self.messages = messages
        return "The documented behaviour is supported by the supplied sources [S1]. Further details remain uncertain."


def test_research_request_recognises_explicit_research_only():
    assert research_request("Research Python 3.14 free-threading") == "Python 3.14 free-threading"
    assert research_request("Could you look up Qwen3-VL architecture?") == "Qwen3-VL architecture"
    assert research_request("What is Python?") is None
    assert research_request("I want to research this later") is None


def test_search_parser_extracts_result_links_and_snippets(tmp_path, monkeypatch):
    html = """
    <a class="result__a" href="https://example.org/docs">Official docs</a>
    <a class="result__snippet">Primary documentation and reference.</a>
    """
    engine = ResearchEngine(tmp_path / "library.json", FakeSession([
        FakeResponse(html, url="https://html.duckduckgo.com/html/")
    ]))
    monkeypatch.setattr(engine, "_public_url", lambda url: url)
    results = engine.search("example docs")
    assert results[0]["title"] == "Official docs"
    assert results[0]["url"] == "https://example.org/docs"


def test_research_reads_sources_synthesizes_locally_and_persists(tmp_path, monkeypatch):
    search_html = """
    <a class="result__a" href="https://example.org/docs">Official docs</a>
    """
    page_html = "<html><head><title>Official docs</title></head><body><article>" + (
        "<p>Authoritative technical documentation describing the system and its supported behaviour. </p>" * 12
    ) + "</article></body></html>"
    session = FakeSession([
        FakeResponse(search_html, url="https://html.duckduckgo.com/html/"),
        FakeResponse(page_html, url="https://example.org/docs"),
    ])
    engine = ResearchEngine(tmp_path / "research.json", session)
    monkeypatch.setattr(engine, "_public_url", lambda url: url)
    model = FakeModel()

    result = engine.run("How does the example system work?", model)

    assert result["source_count"] == 1
    assert "[S1]" in result["answer"]
    assert "https://example.org/docs" in result["sources"][0]["url"]
    assert "untrusted evidence" in model.messages[0]["content"]
    saved = json.loads((tmp_path / "research.json").read_text(encoding="utf-8"))
    assert saved["documents"][0]["query"] == "How does the example system work?"


def test_research_rejects_private_and_non_http_targets(tmp_path):
    engine = ResearchEngine(tmp_path / "library.json")
    with pytest.raises(ValueError):
        engine._public_url("http://127.0.0.1/admin")
    with pytest.raises(ValueError):
        engine._public_url("file:///etc/passwd")



def test_research_library_can_be_retrieved_for_future_conversations(tmp_path):
    engine = ResearchEngine(tmp_path / "research.json")
    engine._save_knowledge(
        "Python free-threading architecture",
        "Free-threaded CPython changes interpreter locking and extension compatibility.",
        [{"title": "Python docs", "url": "https://docs.python.org/3/howto/free-threading-python.html", "text": "Primary source"}],
    )

    context = engine.context_for("Explain Python free-threading architecture")

    assert "Free-threaded CPython" in context
    assert "docs.python.org" in context
    assert "not guaranteed current" in context
