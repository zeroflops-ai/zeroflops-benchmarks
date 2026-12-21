"""Compile an adapter on ZeroFlops, wait for it, chat with it, and download + verify the .kmap.

    pip install "zeroflops[openai] @ git+https://github.com/Webwurks-studio/zeroflops-benchmarks"
    export ZEROFLOPS_API_KEY=pk_live_...
    python examples/quickstart.py train.jsonl
"""
import sys

from zeroflops import ZeroFlops

zf = ZeroFlops()
job = zf.compile("invoices-v1", eval_preset="strict_json", training=sys.argv[1], idempotency_key="invoices-v1")
adapter = zf.wait_ready(job["adapter"]["id"])
print("READY", adapter["model"], adapter["eval"])

r = zf.openai().chat.completions.create(
    model=adapter["model"], temperature=0,
    messages=[{"role": "user", "content": "Invoice 5120 from Globex, 2 gaskets at 4.10"}],
    response_format={"type": "json_object"})
print(r.choices[0].message.content)

path = zf.download(adapter["id"], expect_base_sha256=zf.health()["base_model_sha256"])  # sha256, size, base
print("saved", path, path.stat().st_size, "bytes")
