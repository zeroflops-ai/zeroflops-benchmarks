import hashlib
import hmac
import json
import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zeroflops import APIError, ZeroFlops, verify_webhook  # noqa: E402


def client(handler, **kw):
    return ZeroFlops(api_key="pk_test_x", base_url="https://api.test/v1", transport=httpx.MockTransport(handler), **kw)


def test_compile_body_and_headers():
    seen = {}

    def h(req):
        seen["path"], seen["body"], seen["hdr"] = req.url.path, json.loads(req.content), req.headers
        return httpx.Response(202, json={"object": "adapter.compile_job", "id": "cjob_1"})
    c = client(h, tokenwire_pass="tw1.a.b")
    j = c.compile("acme", eval_preset="strict_json", training=[{"messages": [{"role": "user", "content": "x"}]}],
                  idempotency_key="k1")
    assert j["id"] == "cjob_1" and seen["path"] == "/v1/adapters/compile"
    assert seen["body"]["training_jsonl"].startswith('{"messages"') and seen["body"]["base_model"] == "qwen3-8b"
    assert seen["hdr"]["authorization"] == "Bearer pk_test_x" and seen["hdr"]["idempotency-key"] == "k1"
    assert seen["hdr"]["x-tokenwire-pass"] == "tw1.a.b"
    with pytest.raises(ValueError):
        c.compile("x", eval_preset="sql")


def test_list_paginates():
    pages = {None: {"data": [{"id": "a"}, {"id": "b"}], "has_more": True, "next_cursor": "b"},
             "b": {"data": [{"id": "c"}], "has_more": False, "next_cursor": None}}
    c = client(lambda req: httpx.Response(200, json=pages[req.url.params.get("after")]))
    assert [a["id"] for a in c.list(limit=2)] == ["a", "b", "c"]


def test_errors_and_retry_after(monkeypatch):
    calls = []
    monkeypatch.setattr(time, "sleep", lambda s: calls.append(s))

    def h(req):
        if len(calls) < 1:
            return httpx.Response(429, headers={"Retry-After": "2"}, json={"error": {"code": "rate_limit_exceeded"}})
        return httpx.Response(402, json={"error": {"type": "billing_error", "code": "spend_limit_reached", "message": "m"}})
    with pytest.raises(APIError) as e:
        client(h).get("adp_1")
    assert calls == [2] and e.value.status == 402 and e.value.code == "spend_limit_reached"


def test_verify_webhook():
    body = b'{"id":"evt_1","type":"adapter.ready"}'
    t = int(time.time())
    sig = f"t={t},v1={hmac.new(b's', f'{t}.'.encode() + body, hashlib.sha256).hexdigest()}"
    assert verify_webhook("s", body, sig)["id"] == "evt_1"
    with pytest.raises(ValueError):
        verify_webhook("other", body, sig)
    old = t - 1000
    with pytest.raises(ValueError):
        verify_webhook("s", body, f"t={old},v1={hmac.new(b's', f'{old}.'.encode() + body, hashlib.sha256).hexdigest()}")
