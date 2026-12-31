"""The client against a local HTTP server that misbehaves on purpose."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from dtom.llm import client as C


@pytest.fixture
def server(monkeypatch):
    state = dict(script=[], hits=0, bodies=[])

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            state["hits"] += 1
            state["bodies"].append((self.headers["Authorization"], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            code, text = state["script"].pop(0) if state["script"] else (200, "ok")
            body = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{s.server_port}")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    yield state
    s.shutdown()


CFG = dict(base_url="", per_minute=100, per_hour=100, max_retries=3, timeout=5)
MSG = [{"role": "user", "content": "x"}]


def test_retry_then_cache(server, tmp_path):
    server["script"] = [(429, ""), (200, ""), (200, "answer")]       # throttled, empty, good
    c = C.Client({"id": "m"}, CFG, tmp_path / "c.sqlite")
    r = c.chat(MSG)
    assert r["text"] == "answer" and r["attempts"] == 3 and not r["cached"] and r["prompt_tokens"] == 5
    assert server["bodies"][0][0] == "Bearer test-key"
    assert c.chat(MSG)["cached"] and server["hits"] == 3
    assert C.Client({"id": "m"}, CFG, tmp_path / "c.sqlite", offline=True).chat(MSG)["cached"]
    with pytest.raises(C.LLMError):
        C.Client({"id": "other"}, CFG, tmp_path / "c.sqlite", offline=True).chat(MSG)


def test_failures_raise_and_are_not_cached(server, tmp_path):
    server["script"] = [(503, "")] * 3 + [(401, "")]
    c = C.Client({"id": "m"}, CFG, tmp_path / "c.sqlite")
    with pytest.raises(C.LLMError, match="gave up"):
        c.chat(MSG)
    with pytest.raises(C.LLMError, match="LLM_API_KEY"):
        c.chat(MSG)


def test_rate_limit_is_shared(tmp_path, monkeypatch):
    from dtom.llm import cache as K
    now = [1000.0]
    monkeypatch.setattr(K.time, "time", lambda: now[0])
    monkeypatch.setattr(K.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    a, b = K.Cache(tmp_path / "c.sqlite"), K.Cache(tmp_path / "c.sqlite")
    for i in range(6):
        (a if i % 2 else b).acquire("m", 3, 100)
    assert now[0] >= 1060


def test_key_never_written(server, tmp_path):
    C.Client({"id": "m"}, CFG, tmp_path / "c.sqlite").chat(MSG)
    assert all(b"test-key" not in p.read_bytes() for p in tmp_path.iterdir())
