from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

import httpx

DEFAULT_BASE_URL = "https://api.zeroflops.com/v1"


class APIError(Exception):
    def __init__(self, status: int, error: Dict[str, Any], headers=None):
        self.status, self.error = status, error or {}
        self.type, self.code, self.param = self.error.get("type"), self.error.get("code"), self.error.get("param")
        self.retry_after = int(headers["retry-after"]) if headers and headers.get("retry-after") else None
        super().__init__(f"{status} {self.code}: {self.error.get('message')}")


class ZeroFlops:
    """client = ZeroFlops()  # reads ZEROFLOPS_API_KEY (and ZEROFLOPS_BASE_URL)"""

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, timeout: float = 60.0,
                 tokenwire_pass: Optional[str] = None, max_retries: int = 2, transport=None):
        self.api_key = api_key or os.environ.get("ZEROFLOPS_API_KEY")
        if not self.api_key:
            raise ValueError("pass api_key or set ZEROFLOPS_API_KEY")
        self.base_url = (base_url or os.environ.get("ZEROFLOPS_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.max_retries = max_retries
        headers = {"Authorization": f"Bearer {self.api_key}", "User-Agent": "zeroflops-python/0.2"}
        if tokenwire_pass:
            headers["X-TokenWire-Pass"] = tokenwire_pass
        self._h = httpx.Client(base_url=self.base_url, headers=headers, timeout=timeout, transport=transport)

    # ------------------------------------------------------------------ http
    def _req(self, method: str, path: str, **kw) -> Any:
        for attempt in range(self.max_retries + 1):
            r = self._h.request(method, path, **kw)
            if r.status_code in (429, 503) and attempt < self.max_retries:
                time.sleep(min(30, int(r.headers.get("retry-after", "1"))))
                continue
            if r.status_code >= 400:
                try:
                    err = r.json().get("error", {})
                except ValueError:
                    err = {"message": r.text[:300]}
                raise APIError(r.status_code, err, r.headers)
            return r.json() if r.headers.get("content-type", "").startswith("application/json") else r.content
        raise AssertionError("unreachable")

    # ------------------------------------------------------------------ adapters
    def compile(self, name: str, *, eval_preset: str, base_model: str = "qwen3-8b",
                training: Union[str, Path, List[dict], None] = None, training_dataset_url: Optional[str] = None,
                eval: Union[str, Path, List[dict], None] = None, holdout_fraction: Optional[float] = None,
                webhook_url: Optional[str] = None, metadata: Optional[Dict[str, str]] = None,
                idempotency_key: Optional[str] = None) -> dict:
        """Start compiling an adapter. `training` is JSONL text, a path to a .jsonl file, or a list of
        {"messages": [...]} examples; or pass training_dataset_url (HTTPS, e.g. a pre-signed URL)."""
        body: Dict[str, Any] = {"name": name, "base_model": base_model, "eval_preset": eval_preset}
        body.update(self._dataset(training, training_dataset_url, eval, holdout_fraction, webhook_url, metadata))
        return self._req("POST", "/adapters/compile", json=body, headers=self._idem(idempotency_key))

    def create_version(self, adapter_id: str, *, training=None, training_dataset_url=None, eval=None,
                       holdout_fraction=None, webhook_url=None, metadata=None, eval_preset=None,
                       idempotency_key: Optional[str] = None) -> dict:
        body = self._dataset(training, training_dataset_url, eval, holdout_fraction, webhook_url, metadata)
        if eval_preset:
            body["eval_preset"] = eval_preset
        return self._req("POST", f"/adapters/{adapter_id}/versions", json=body, headers=self._idem(idempotency_key))

    def get(self, adapter_id: str) -> dict:
        return self._req("GET", f"/adapters/{adapter_id}")

    def list(self, limit: int = 100) -> Iterator[dict]:
        after = None
        while True:
            p = self._req("GET", "/adapters", params={"limit": limit, **({"after": after} if after else {})})
            yield from p["data"]
            if not p.get("has_more"):
                return
            after = p["next_cursor"]

    def delete(self, adapter_id: str) -> dict:
        return self._req("DELETE", f"/adapters/{adapter_id}")

    def models(self) -> List[dict]:
        return self._req("GET", "/models")["data"]

    def wait_ready(self, adapter_id: str, timeout: float = 1800, poll: float = 5.0, version: Optional[int] = None) -> dict:
        """Block until the adapter (or the given version) is READY; raises APIError-like RuntimeError on FAILED."""
        t0 = time.time()
        while True:
            a = self.get(adapter_id)
            pend = a.get("pending_version")
            if version is None or a["version"] == version:
                if a["status"] == "READY" and (version is not None or not pend or pend["status"] == "FAILED"):
                    return a
                if a["status"] == "FAILED":
                    raise RuntimeError(f"compile failed: {a.get('error')}")
            if pend and pend["version"] == version and pend["status"] == "FAILED":
                raise RuntimeError(f"version {version} failed: {pend.get('error')}")
            if time.time() - t0 > timeout:
                raise TimeoutError(f"{adapter_id} not READY after {timeout:.0f}s")
            time.sleep(poll)

    def artifact(self, adapter_id: str, version: Optional[int] = None) -> dict:
        """Signed download URL plus manifest (file sha256, size_bytes, base_model, base_model_sha256)."""
        return self._req("GET", f"/adapters/{adapter_id}/artifact", params={"version": version} if version else None)

    def health(self) -> dict:
        """Public health of the serving fleet, including the SHA-256 of the base weights being served."""
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        r = self._h.get(root + "/healthz")
        if r.status_code >= 400:
            raise APIError(r.status_code, {"message": r.text[:300]}, r.headers)
        return r.json()

    def download(self, adapter_id: str, path: Union[str, Path, None] = None, version: Optional[int] = None,
                 expect_base_sha256: Optional[str] = None) -> Path:
        """Download the .kmap, check its SHA-256 and size against the manifest (and, if given, that it is bound to
        the base you expect), write it and return the file path."""
        art = self.artifact(adapter_id, version)
        m = art["manifest"]
        data = httpx.get(art["download_url"], timeout=60).content
        if hashlib.sha256(data).hexdigest() != m["sha256"]:
            raise ValueError("downloaded artifact does not match its manifest sha256")
        if m.get("size_bytes") is not None and len(data) != m["size_bytes"]:
            raise ValueError("downloaded artifact does not match its manifest size")
        if expect_base_sha256 and m.get("base_model_sha256") != expect_base_sha256:
            raise ValueError("artifact is bound to a different base model than expected")
        out = Path(path) if path else Path(m["file_name"])
        out.write_bytes(data)
        return out

    def openai(self, **kw):
        """An OpenAI SDK client pointed at ZeroFlops: client.openai().chat.completions.create(model=..., ...)."""
        from openai import OpenAI
        extra = {"X-TokenWire-Pass": self._h.headers["X-TokenWire-Pass"]} if "X-TokenWire-Pass" in self._h.headers else None
        return OpenAI(api_key=self.api_key, base_url=self.base_url, default_headers=extra, **kw)

    def chat(self, model: str, messages: List[dict], **params) -> dict:
        """Plain-HTTP chat completion (non-streaming); for streaming use .openai()."""
        return self._req("POST", "/chat/completions", json={"model": model, "messages": messages, **params})

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _idem(key):
        return {"Idempotency-Key": key} if key else None

    @staticmethod
    def _jsonl(x) -> str:
        if isinstance(x, list):
            return "\n".join(json.dumps(e) for e in x)
        if isinstance(x, Path) or (isinstance(x, str) and "\n" not in x and x.endswith(".jsonl") and os.path.exists(x)):
            return Path(x).read_text()
        return x

    def _dataset(self, training, url, ev, holdout, webhook_url, metadata) -> dict:
        if (training is None) == (url is None):
            raise ValueError("give exactly one of training or training_dataset_url")
        b: Dict[str, Any] = {"training_jsonl": self._jsonl(training)} if training is not None else {"training_dataset_url": url}
        if ev is not None:
            b["eval_jsonl"] = self._jsonl(ev)
        if holdout is not None:
            b["holdout_fraction"] = holdout
        if webhook_url:
            b["webhook_url"] = webhook_url
        if metadata:
            b["metadata"] = metadata
        return b


def verify_webhook(secret: Union[str, bytes], body: bytes, signature_header: str, tolerance_s: int = 300) -> dict:
    """Check a ZeroFlops-Signature header (t=<unix>,v1=<hex HMAC-SHA256 of "<t>.<body>">); returns the event."""
    secret = secret.encode() if isinstance(secret, str) else secret
    parts = dict(p.split("=", 1) for p in signature_header.split(",") if "=" in p)
    t, v1 = int(parts.get("t", "0")), parts.get("v1", "")
    if abs(time.time() - t) > tolerance_s:
        raise ValueError("webhook timestamp outside tolerance")
    want = hmac.new(secret, f"{t}.".encode() + body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(want, v1):
        raise ValueError("bad webhook signature")
    return json.loads(body)
