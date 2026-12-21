#!/usr/bin/env python3
"""Verify ZeroFlops yourself, against the live API. MIT.

Checks quality, speed and isolation directly against api.zeroflops.com with your own key. The default run fits
easily in the $2 free credit of a new Pay As You Go account (about $0.10 of tokens; add --compile for one $0.25
compile). Nothing here needs a GPU or any ZeroFlops software beyond this file and the `zeroflops` client.

    pip install -e .                       # from the repository root
    export ZEROFLOPS_API_KEY=pk_live_...   # https://zeroflops.com/console -> API keys
    python benchmarks/verify_live.py                       # quality + speed + isolation (~6 min)
    python benchmarks/verify_live.py --compile             # + compile, artifact checks and zero-residue delete
    python benchmarks/verify_live.py --key-b pk_live_...   # + cross-account prefix-cache timing test
    python benchmarks/verify_live.py --json report.json    # machine-readable report

Sections (each check prints PASS / FAIL / WARN / INFO):
  models      /v1/models lists the base and the catalog specialists; /healthz publishes the served base SHA-256
  quality     the catalog specialists on the held-out split of the public suites in benchmarks/suites.py (the
              same items and metrics as the published tables), next to the base model with the same short prompt
              and, with --strong-prompt, the base model with the strong prompts from benchmarks/strong_prompts.py
  speed       streamed time to first token and decode rate per specialist vs the base; then one burst where
              every concurrent request names a different specialist vs the same burst on the base alone
  isolation   a long unique prefix is warmed on one specialist, then timed on another specialist (and, with
              --key-b, from another account): it must look as cold as a never-seen prefix, never warm
  compile     (--compile) compile from 100 public training examples, check the artifact's SHA-256, size and base
              binding against /healthz, DELETE it, and confirm every delete step plus 404s afterwards

What it can't show: the throughput of a dedicated GPU. Over the public internet, on a shared cluster, timings
include your network and other customers' load. The GPU-level comparison with vLLM multi-LoRA is
benchmarks/bench_decode.py, on your own GPU, next to our raw results in results/.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import statistics
import string
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import httpx  # noqa: E402

from scoring import GEN_TOKENS, score  # noqa: E402
from suites import load_suite  # noqa: E402
from zeroflops import APIError, ZeroFlops  # noqa: E402

BASE = "qwen3-8b"
CATALOG = {"erp_json": "std_erp_json", "client_sql": "std_client_sql", "ticket_route": "std_ticket_route"}
METRIC = {"erp_json": "field F1", "client_sql": "execution accuracy", "ticket_route": "macro F1"}
# Published on zeroflops.com/docs/benchmarks: catalog specialists through the chat API, 50 held-out items each.
PUBLISHED = {"erp_json": 0.998, "client_sql": 0.94, "ticket_route": 0.955}
PRICE_MTOK, PRICE_COMPILE = 0.35, 0.25
RESULTS, USAGE = [], {"tokens": 0, "compiles": 0}
COLOR = sys.stdout.isatty()


def mark(status, name, detail="", section=""):
    RESULTS.append({"section": section, "status": status, "check": name, "detail": detail})
    c = {"PASS": "32", "FAIL": "31", "WARN": "33", "INFO": "36"}[status]
    tag = f"\033[{c}m{status:>4}\033[0m" if COLOR else f"{status:>4}"
    print(f"  {tag}  {name}" + (f"  -  {detail}" if detail else ""), flush=True)


class Pacer:
    """Keep under the per-key rate limit (Pay As You Go: 60 requests/min)."""

    def __init__(self, rpm):
        self.gap, self.next, self.lock = 60.0 / rpm, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        time.sleep(max(0.0, t - now))


class Live:
    def __init__(self, key, base_url, rpm):
        self.zf = ZeroFlops(api_key=key, base_url=base_url, timeout=180, max_retries=4)
        self.key, self.url, self.pace = key, self.zf.base_url, Pacer(rpm)

    def chat(self, model, messages, max_tokens, **kw):
        self.pace.wait()
        r = self.zf.chat(model, messages, temperature=0, max_tokens=max_tokens, **kw)
        USAGE["tokens"] += (r.get("usage") or {}).get("total_tokens", 0)
        return r["choices"][0]["message"]["content"] or ""

    def stream(self, model, messages, max_tokens):
        """One streamed completion: (ttft_s, total_s, completion_tokens)."""
        self.pace.wait()
        body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens, "stream": True,
                "stream_options": {"include_usage": True}}
        h = {"Authorization": f"Bearer {self.key}"}
        t0, ttft, toks = time.perf_counter(), None, 0
        with httpx.stream("POST", self.url + "/chat/completions", json=body, headers=h, timeout=180) as r:
            if r.status_code != 200:
                raise APIError(r.status_code, {"message": r.read()[:300].decode(errors="replace")}, r.headers)
            for line in r.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                o = json.loads(line[6:])
                if o.get("usage"):
                    toks = o["usage"].get("completion_tokens", toks)
                    USAGE["tokens"] += o["usage"].get("total_tokens", 0)
                for ch in o.get("choices", []):
                    if (ch.get("delta") or {}).get("content") and ttft is None:
                        ttft = time.perf_counter() - t0
        return ttft or (time.perf_counter() - t0), time.perf_counter() - t0, toks


def user(prompt):
    return [{"role": "user", "content": prompt.rstrip("\n")}]


# --------------------------------------------------------------------------------------------- sections
def check_models(live):
    s = "models"
    print("\nmodels", flush=True)
    ids = {m["id"] for m in live.zf.models()}
    mark("PASS" if BASE in ids else "FAIL", f"base model {BASE} listed", section=s)
    for suite, name in CATALOG.items():
        mid = f"{BASE}:{name}"
        mark("PASS" if mid in ids or name in ids else "FAIL", f"catalog specialist {mid} listed", section=s)
    h = live.zf.health()
    sha = h.get("base_model_sha256", "")
    ok = len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)
    mark("PASS" if ok else "FAIL", "/healthz publishes the served base SHA-256", sha[:16] + "...", section=s)
    return sha


def check_quality(live, n, n_base, strong, workers):
    s = "quality"
    print(f"\nquality (held-out items from benchmarks/suites.py, temperature 0)", flush=True)
    out = {}
    for suite, name in CATALOG.items():
        _, test = load_suite(suite)
        items = test[:n]
        model = f"{BASE}:{name}"
        with cf.ThreadPoolExecutor(workers) as ex:
            preds = list(ex.map(lambda it: live.chat(model, user(it["prompt"]), GEN_TOKENS[suite]), items))
        r = score(suite, items, preds)
        row = {"kmap": r["primary"], "n": len(items)}
        if n_base:
            bi = test[:n_base]
            with cf.ThreadPoolExecutor(workers) as ex:
                bp = list(ex.map(lambda it: live.chat(BASE, user(it["prompt"]), GEN_TOKENS[suite]), bi))
            row["base"] = score(suite, bi, bp)["primary"]
        if strong:
            from strong_prompts import pick_examples, strong_messages
            train, _ = load_suite(suite)
            shots = pick_examples(suite, train)
            si = test[:n_base or n]
            with cf.ThreadPoolExecutor(workers) as ex:
                sp = list(ex.map(lambda it: live.chat(BASE, strong_messages(suite, shots, it["prompt"]),
                                                      GEN_TOKENS[suite]), si))
            row["strong_prompt"] = score(suite, si, sp)["primary"]
        pub = PUBLISHED[suite]
        # 50 items: one item is worth 0.02, so allow a few items of slack against the published figure
        ok = row["kmap"] >= pub - 0.06
        detail = f"{METRIC[suite]} {row['kmap']:.3f} on {len(items)} (published {pub})"
        if "base" in row:
            detail += f"; base, same prompt {row['base']:.3f}"
        if "strong_prompt" in row:
            detail += f"; base, strong prompt {row['strong_prompt']:.3f}"
        mark("PASS" if ok else "FAIL", f"{model}", detail, section=s)
        out[suite] = row
    return out


def check_speed(live, reps, burst):
    s = "speed"
    print("\nspeed (over the public internet: includes your network and shared-cluster load)", flush=True)
    _, test = load_suite("erp_json")
    msgs = user(test[0]["prompt"])
    rows = {}
    for model in [BASE] + [f"{BASE}:{n}" for n in CATALOG.values()]:
        runs = [live.stream(model, msgs, 200) for _ in range(reps)]
        ttft = statistics.median(r[0] for r in runs)
        rate = statistics.median(r[2] / max(1e-6, r[1] - r[0]) for r in runs if r[2] > 1) if any(r[2] > 1 for r in runs) else 0
        rows[model] = {"ttft_ms": ttft * 1e3, "decode_tok_s": rate}
        mark("INFO", model, f"TTFT {ttft * 1e3:.0f} ms median, decode {rate:.0f} tok/s per stream", section=s)
    base_rate = rows[BASE]["decode_tok_s"] or 1
    worst = min(v["decode_tok_s"] for k, v in rows.items() if k != BASE)
    mark("PASS" if worst >= 0.8 * base_rate else "WARN", "per-stream decode with a specialist vs the base",
         f"slowest specialist at {100 * worst / base_rate:.0f}% of the base (published: 97.5-99.8% on a dedicated GPU)",
         section=s)

    def burst_run(models):
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(len(models)) as ex:
            res = list(ex.map(lambda m: live.stream(m, msgs, 128), models))
        return sum(r[2] for r in res) / (time.perf_counter() - t0)
    spec = [f"{BASE}:{n}" for n in CATALOG.values()]
    mixed = [spec[i % len(spec)] for i in range(burst)]
    b = burst_run([BASE] * burst)
    m = burst_run(mixed)
    rows["burst"] = {"n": burst, "base_tok_s": b, "mixed_specialists_tok_s": m}
    mark("PASS" if m >= 0.8 * b else "WARN", f"burst of {burst} concurrent requests, a different specialist per request",
         f"{m:.0f} tok/s aggregate vs {b:.0f} tok/s with the base alone ({100 * m / max(b, 1e-6):.0f}%)", section=s)
    return rows


def _prefix(n_words=900):
    rng = random.SystemRandom()
    return " ".join("".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(3, 9))) for _ in range(n_words))


def check_isolation(live, live_b, reps):
    s = "isolation"
    print("\nisolation (prefix-cache timing; every prefix is fresh random text)", flush=True)
    a_model, b_model = f"{BASE}:{CATALOG['erp_json']}", f"{BASE}:{CATALOG['ticket_route']}"

    def ttft(lv, model, text):
        return lv.stream(model, [{"role": "user", "content": text + "\nReply with OK."}], 2)[0]

    rows = []
    for _ in range(reps):
        shared, fresh = _prefix(), _prefix()
        for _ in range(2):
            ttft(live, a_model, shared)                 # warm the shared prefix on specialist A
        warm = ttft(live, a_model, shared)              # same specialist, same prefix: may hit its own cache
        other = ttft(live, b_model, shared)             # other specialist, same prefix: must be cold
        cold = ttft(live, b_model, fresh)               # other specialist, never-seen prefix: the cold baseline
        row = {"warm_same_tenant_ms": warm * 1e3, "other_specialist_same_prefix_ms": other * 1e3, "cold_ms": cold * 1e3}
        if live_b:
            row["other_account_same_prefix_ms"] = ttft(live_b, a_model, shared) * 1e3
            row["other_account_cold_ms"] = ttft(live_b, a_model, _prefix()) * 1e3
        rows.append(row)
    med = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
    mark("INFO", "TTFT medians (ms)", ", ".join(f"{k} {v:.0f}" for k, v in med.items()), section=s)
    # a cache hit on a ~2,000-token prefix shows up as a large TTFT drop; "same as cold" within noise is the pass
    if med["warm_same_tenant_ms"] > 0.75 * med["cold_ms"]:
        mark("WARN", "no own-cache speed-up visible on this run", "network noise may hide cache effects; "
             "re-run with --isolation-reps 8 for a stronger test", section=s)
    gap = med["cold_ms"] - med["other_specialist_same_prefix_ms"]
    mark("PASS" if gap < 0.35 * med["cold_ms"] else "FAIL", "another specialist can't reuse the warmed prefix",
         f"{med['other_specialist_same_prefix_ms']:.0f} ms vs cold {med['cold_ms']:.0f} ms", section=s)
    if live_b:
        gap = med["other_account_cold_ms"] - med["other_account_same_prefix_ms"]
        mark("PASS" if gap < 0.35 * med["other_account_cold_ms"] else "FAIL",
             "another account can't reuse the warmed prefix (no cross-tenant timing oracle)",
             f"{med['other_account_same_prefix_ms']:.0f} ms vs cold {med['other_account_cold_ms']:.0f} ms", section=s)
    else:
        mark("INFO", "cross-account test skipped", "pass --key-b with a key from a second account", section=s)
    return {"medians_ms": med, "runs": rows}


def check_compile(live, base_sha, timeout):
    s = "compile"
    print("\ncompile, artifact and delete (one $0.25 compile)", flush=True)
    train, test = load_suite("erp_json")
    examples = [{"messages": [{"role": "user", "content": it["prompt"].rstrip("\n")},
                              {"role": "assistant", "content": it["target"].strip()}]} for it in train[:100]]
    name = f"verify-live-{int(time.time())}"
    job = live.zf.compile(name, eval_preset="strict_json", training=examples, idempotency_key=name)
    USAGE["compiles"] += 1
    aid = job["adapter"]["id"]
    out = {"adapter_id": aid}
    try:
        t0 = time.time()
        a = live.zf.wait_ready(aid, timeout=timeout)
        out["compile_s"] = time.time() - t0
        mark("PASS", "compiled from 100 public examples", f"{aid} READY in {out['compile_s']:.0f} s, eval {a.get('eval')}",
             section=s)
        art = live.zf.artifact(aid)
        m = art["manifest"]
        data = httpx.get(art["download_url"], timeout=60).content
        import hashlib
        mark("PASS" if hashlib.sha256(data).hexdigest() == m["sha256"] else "FAIL", "artifact matches its manifest SHA-256",
             section=s)
        mark("PASS" if len(data) == m["size_bytes"] else "FAIL", "artifact size matches the manifest",
             f"{len(data):,} B", section=s)
        mark("PASS" if len(data) < 64 * 1024 else "FAIL", "artifact is kilobyte-scale", f"{len(data):,} B", section=s)
        mark("PASS" if m.get("base_model_sha256") == base_sha else "FAIL",
             "artifact is bound to the base the fleet serves (manifest vs /healthz)", section=s)
        pred = live.chat(a["model"], user(test[0]["prompt"]), GEN_TOKENS["erp_json"])
        mark("PASS" if pred.strip().startswith("{") else "WARN", "the new specialist answers", pred.strip()[:60], section=s)
    finally:
        d = live.zf.delete(aid)
        flags = {k: d.get(k) for k in ("serving_revoked", "kv_cache_purged", "artifact_deleted")}
        mark("PASS" if all(flags.values()) else "FAIL", "DELETE confirms every step", json.dumps(flags), section=s)
        out["delete"] = flags
    for what, fn in (("chat", lambda: live.chat(f"{BASE}:{aid}", user("hi"), 4)), ("artifact", lambda: live.zf.artifact(aid))):
        try:
            fn()
            mark("FAIL", f"{what} on the deleted adapter is refused", "it still answered", section=s)
        except APIError as e:
            mark("PASS" if e.status == 404 else "FAIL", f"{what} on the deleted adapter is refused", f"HTTP {e.status}", section=s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--key", default=os.environ.get("ZEROFLOPS_API_KEY"))
    ap.add_argument("--key-b", default=os.environ.get("ZEROFLOPS_API_KEY_B"), help="a key from a second account")
    ap.add_argument("--base-url", default=os.environ.get("ZEROFLOPS_BASE_URL", "https://api.zeroflops.com/v1"))
    ap.add_argument("--n", type=int, default=50, help="held-out items per suite for the specialists (published: 50)")
    ap.add_argument("--n-base", type=int, default=20, help="items per suite for the base model (0 to skip)")
    ap.add_argument("--strong-prompt", action="store_true", help="also score the base with the strong prompts")
    ap.add_argument("--rpm", type=float, default=50, help="request pacing per key (Pay As You Go limit: 60/min)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--speed-reps", type=int, default=3)
    ap.add_argument("--burst", type=int, default=6)
    ap.add_argument("--isolation-reps", type=int, default=3)
    ap.add_argument("--compile", action="store_true", help="compile, verify and delete one adapter ($0.25)")
    ap.add_argument("--compile-timeout", type=int, default=900)
    ap.add_argument("--only", default="models,quality,speed,isolation,compile")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if not a.key:
        sys.exit("set ZEROFLOPS_API_KEY or pass --key (create one at https://zeroflops.com/console)")
    only = set(a.only.split(","))
    live = Live(a.key, a.base_url, a.rpm)
    live_b = Live(a.key_b, a.base_url, a.rpm) if a.key_b else None
    report = {"base_url": live.url, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.time()
    try:
        base_sha = check_models(live) if "models" in only else live.zf.health().get("base_model_sha256")
        report["base_model_sha256"] = base_sha
        if "quality" in only:
            report["quality"] = check_quality(live, a.n, a.n_base, a.strong_prompt, a.workers)
        if "speed" in only:
            report["speed"] = check_speed(live, a.speed_reps, a.burst)
        if "isolation" in only:
            report["isolation"] = check_isolation(live, live_b, a.isolation_reps)
        if a.compile and "compile" in only:
            report["compile"] = check_compile(live, base_sha, a.compile_timeout)
    except APIError as e:
        mark("FAIL", "API error", str(e))
        if e.status == 402:
            print("  out of credit or over a spend cap: top up in the console or raise the key's cap", flush=True)
    cost = USAGE["tokens"] * PRICE_MTOK / 1e6 + USAGE["compiles"] * PRICE_COMPILE
    report.update(results=RESULTS, usage=USAGE, approx_cost_usd=round(cost, 4), wall_s=round(time.time() - t0, 1))
    fails = sum(r["status"] == "FAIL" for r in RESULTS)
    print(f"\n{len(RESULTS)} checks, {fails} failed. {USAGE['tokens']:,} tokens, about ${cost:.2f} of credit, "
          f"{report['wall_s']:.0f} s.", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
