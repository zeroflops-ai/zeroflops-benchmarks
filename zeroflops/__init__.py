"""Thin Python client for the ZeroFlops API (api.zeroflops.com). MIT licensed.

Adapters (compile, versions, artifacts) go through this client; chat completions are OpenAI-compatible, so use the
OpenAI SDK with base_url="https://api.zeroflops.com/v1" (ZeroFlops.openai() builds one for you)."""
from zeroflops.client import APIError, ZeroFlops, verify_webhook  # noqa: F401

__version__ = "0.2.0"
