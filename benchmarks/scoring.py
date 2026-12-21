"""Scoring for the four synthetic suites: the exact metrics behind the published quality tables. MIT.

Pure Python (no torch): used by verify_live.py and strong_prompt_baseline.py on model outputs from any
OpenAI-compatible endpoint.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Dict, List

from suites import build_sql_db

# max_tokens per suite, as in the published runs
GEN_TOKENS = {"erp_json": 360, "client_sql": 130, "brand_voice": 120, "ticket_route": 32}

# ------------------------------------------------------------------ metrics
def _first_json(s: str):
    s = s.strip()
    line = s.splitlines()[0] if s else ""
    try:
        return json.loads(line)
    except Exception:
        return None


def _leaves(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, f"{p}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _leaves(v, f"{p}[{i}]")
    else:
        yield (p, json.dumps(o))


def _f1(pred: set, gold: set) -> float:
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    pr, rc = tp / len(pred), tp / len(gold)
    return 2 * pr * rc / (pr + rc)


def _erp_schema_ok(o) -> bool:
    try:
        return (isinstance(o["vendor"]["name"], str) and isinstance(o["vendor"]["vat_id"], str)
                and re.fullmatch(r"\d{4}-\d{2}-\d{2}", o["invoice"]["date"]) is not None
                and isinstance(o["invoice"]["total"], (int, float)) and isinstance(o["line_items"], list)
                and all(set(li) == {"sku", "qty", "unit_price"} for li in o["line_items"])
                and isinstance(o["payment_terms_days"], int))
    except Exception:
        return False


_DB = None


def _sql_exec(q: str):
    global _DB
    if _DB is None:
        _DB = build_sql_db()
    try:
        rows = _DB.execute(q).fetchmany(1000)
        return [tuple(round(x, 4) if isinstance(x, float) else x for x in r) for r in rows]
    except Exception:
        return None


def _macro_f1(golds: List[str], preds: List[str]) -> float:
    labels = sorted(set(golds))
    f = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(golds, preds))
        fp = sum(g != lab and p == lab for g, p in zip(golds, preds))
        fn = sum(g == lab and p != lab for g, p in zip(golds, preds))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f) / len(f)


def score(suite: str, items: List[Dict], preds: List[str]) -> Dict:
    n = len(items)
    r: Dict = {"n": n}
    if suite == "erp_json":
        objs = [_first_json(p) for p in preds]
        r["valid_json"] = sum(isinstance(o, dict) for o in objs) / n
        r["schema_ok"] = sum(_erp_schema_ok(o) for o in objs if isinstance(o, dict)) / n
        r["field_f1"] = sum(_f1(set(_leaves(o)) if isinstance(o, dict) else set(), set(_leaves(it["meta"]["gold"])))
                            for o, it in zip(objs, items)) / n
        r["exact"] = sum(o == it["meta"]["gold"] for o, it in zip(objs, items)) / n
        r["primary"] = r["field_f1"]
    elif suite == "client_sql":
        ex, em = 0, 0
        for p, it in zip(preds, items):
            q = (p.strip().splitlines() or [""])[0].strip()
            gold = it["target"].strip()
            em += " ".join(q.lower().split()) == " ".join(gold.lower().split())
            a, b = _sql_exec(q), _sql_exec(gold)
            if a is not None and b is not None:
                ex += (a == b) if "ORDER BY" in gold else (Counter(a) == Counter(b))
        r["exec_acc"], r["exact"] = ex / n, em / n
        r["primary"] = r["exec_acc"]
    elif suite == "brand_voice":
        marks = []
        for p, it in zip(preds, items):
            m = it["meta"]
            t = p.strip()
            marks.append([t.startswith(f"Hey {m['name']},"), "trail-ready" in t, "Happy trails,\nMara @ Fernhill" in t,
                          m["order"] in t, m["item"] in t])
        r["style_score"] = sum(sum(x) / 5 for x in marks) / n
        r["all_markers"] = sum(all(x) for x in marks) / n
        r["primary"] = r["style_score"]
    elif suite == "ticket_route":
        objs = [_first_json(p) for p in preds]
        r["valid_json"] = sum(isinstance(o, dict) for o in objs) / n
        f = []
        for fld in ("category", "priority", "action"):
            g = [it["meta"]["gold"][fld] for it in items]
            pr = [str(o.get(fld)) if isinstance(o, dict) else "<invalid>" for o in objs]
            r[f"macro_f1_{fld}"] = _macro_f1(g, pr)
            f.append(r[f"macro_f1_{fld}"])
        r["macro_f1"] = sum(f) / 3
        r["exact"] = sum(o == it["meta"]["gold"] for o, it in zip(objs, items)) / n
        r["primary"] = r["macro_f1"]
    return r
