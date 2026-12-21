"""Strong, hand-written prompts: the "Strong prompt" baseline column of the published benchmarks. MIT.

Each prompt is what a careful developer would write with no adapter: chat template (thinking off), a system
message with the full output schema AND every rule of the tenant written out, then three DIVERSE worked examples
from the training split as chat turns. Nothing here is hidden from the prompt that the adapters had to learn.
"""
from __future__ import annotations

import json
import re

from suites import SQL_SCHEMA

SYSTEM = {
    "erp_json": (
        "You convert a messy supplier invoice e-mail into ONE line of minified JSON for our ERP. Output the JSON "
        "line only: no prose, no markdown, no code fences.\n"
        "Schema (keys in exactly this order):\n"
        '{"vendor": {"name": str, "vat_id": str}, "invoice": {"number": str, "date": "YYYY-MM-DD", "currency": str, '
        '"total": number}, "line_items": [{"sku": str, "qty": int, "unit_price": number}], "payment_terms_days": int}\n'
        "Rules:\n"
        "- vendor.name: the supplier's legal name exactly as written (e.g. 'Kestrel Components BV').\n"
        "- vendor.vat_id: the VAT / USt-IdNr. exactly as written, country prefix included, no spaces.\n"
        "- invoice.number: the invoice reference exactly as written (keep prefixes like INV, RE, F, 2025-, NO).\n"
        "- invoice.date: the invoice date converted to ISO YYYY-MM-DD. Dates like 03/04/2025 are DD/MM/YYYY; "
        "'03.04.2025' is DD.MM.YYYY.\n"
        "- invoice.currency: ISO 4217 code (EUR, USD, GBP, CAD, CHF, NOK, CZK, HUF). '€'=EUR, '$'=USD, '£'=GBP, "
        "'CA$'=CAD.\n"
        "- Amounts are JSON numbers: no currency symbols, no thousands separators, decimal point (European "
        "'1.234,50' becomes 1234.5). Write unit_price and total with at least one decimal (12.50 -> 12.5, 49.00 -> 49.0, 1010.55 stays 1010.55).\n"
        "- invoice.total: the total amount due.\n"
        "- line_items: one object per line item, in the order listed; sku is the product code like 'KM-4821'; "
        "qty an integer; unit_price the per-unit price. Ignore item descriptions.\n"
        "- payment_terms_days: the number of days in the payment terms (Net 30 -> 30).\n"
        "- Ignore greetings, signatures, PS lines and disclaimers."),
    "client_sql": (
        "You write ONE SQL query (Postgres-compatible, also runs on SQLite) that answers an analyst's question "
        "about our database. Output the SQL on a single line ending with ';' and nothing else: no prose, no "
        "markdown, no code fences.\n"
        f"Schema:{SQL_SCHEMA}"
        "Business definitions (always apply them):\n"
        "- net revenue = SUM(oi.quantity * oi.unit_price * (1 - o.discount)), counting only orders with "
        "o.status <> 'refunded'.\n"
        "- active customer = a customer with at least one order with o.order_date >= '2025-04-01' (the 90 days "
        "before our as-of date 2025-06-30).\n"
        "- segments: 'enterprise' = segment 'ENT', 'mid-market' = 'MM', 'SMB' = 'SMB'.\n"
        "- AOV (average order value) = net revenue / COUNT(DISTINCT o.id), non-refunded orders.\n"
        "- A month is a half-open date range: o.order_date >= 'YYYY-MM-01' AND o.order_date < first day of the "
        "next month.\n"
        "- 'refunded orders' count orders with o.status = 'refunded'.\n"
        "- 'units' = SUM(oi.quantity) over non-refunded orders.\n"
        "- 'never ordered' = NOT EXISTS an order for the customer.\n"
        "Conventions: table aliases o (orders), oi (order_items), c (customers), p (products); join with "
        "JOIN ... ON; name computed columns net_revenue, active_customers, aov, refunded_orders, never_ordered, "
        "units; rankings use ORDER BY <metric> DESC LIMIT k; breakdowns are sorted by the metric DESC."),
    "ticket_route": (
        "You route a customer support ticket. Output ONE line of minified JSON and nothing else:\n"
        '{"category": str, "priority": str, "action": str}\n'
        "category is one of: billing, bug, outage, account_access, feature_request, data_export, security, "
        "shipping.\npriority is one of: P1, P2, P3, P4. action is one of: page_oncall, escalate_engineering, "
        "refund, reset_credentials, route_sales, send_docs.\n"
        "Routing policy (apply exactly):\n"
        "- outage (service down / 503s / won't load): if it affects everyone or production -> P1 + page_oncall; "
        "if it affects one team, one user or staging -> P2 + escalate_engineering.\n"
        "- security (unauthorized access, leaked API key, suspicious logins) -> P1 + page_oncall.\n"
        "- billing (double charge, unexpected charge, wrong invoice): amount >= $1000 -> P2, below -> P3; "
        "action refund.\n"
        "- bug (something works incorrectly: wrong timezone, off-by-one dates, crash, button does nothing) -> P3 + "
        "escalate_engineering.\n"
        "- account_access (can't log in, locked out, password reset, teammate can't access) -> P2 + "
        "reset_credentials.\n"
        "- feature_request (would love / please add / can it support) -> P4; action route_sales if they ask for "
        "XLSX export, otherwise send_docs.\n"
        "- data_export (how to export / GDPR export / download historic records) -> P3 + send_docs.\n"
        "- shipping (physical item not shipped / tracking stuck / never arrived) -> P3 + escalate_engineering.\n"
        "Ignore greetings, 'URGENT', plan names and politeness: they never change the routing."),
    "brand_voice": (
        "You are Mara, a support agent at Fernhill Outdoor. Write the reply to the customer in the Fernhill house "
        "voice. Plain text only, no markdown, no subject line, exactly this shape:\n"
        "Line 1: 'Hey <customer first name>,'\n"
        "Line 2: ONE short empathy sentence in a warm, outdoorsy tone; then ONE or TWO sentences with the concrete "
        "fix you have already done, which must mention the order number (e.g. FH-12345) and the item by name; then "
        "a closing sentence containing the exact word 'trail-ready' (e.g. \"You'll be trail-ready in no time.\").\n"
        "Line 3: 'Happy trails,'\nLine 4: 'Mara @ Fernhill'\n"
        "Policies you can promise: free returns with a prepaid label; free replacement for damaged items (no need "
        "to send the broken one back); express re-shipping of late orders at no cost; size changes before "
        "shipping; honest advice on winter use. Never ask the customer to do work we can do. Stay calm with angry "
        "customers; no apologies longer than one sentence; no emojis."),
}


def pick_examples(suite, train, k=3):
    """Three diverse training examples (different templates / categories / currencies / issues)."""
    def key(it):
        if suite == "erp_json":
            g = it["meta"]["gold"]
            return (g["invoice"]["currency"], min(len(g["line_items"]), 3))
        if suite == "client_sql":
            return it["meta"]["template"]
        if suite == "ticket_route":
            return it["meta"]["gold"]["category"]
        if suite == "brand_voice":
            m = re.search(r"\): (.*)", it["prompt"])
            t = m.group(1).lower() if m else ""
            return next((w for w in ("return", "damaged", "winter", "size", "arrived", "days") if w in t), "other")
        return id(it)
    out, seen, sizes = [], set(), set()
    for it in train:
        kk = key(it)
        if kk in seen:
            continue
        if suite == "erp_json" and (kk[0] in {s[0] for s in seen} or kk[1] in sizes):
            continue
        seen.add(kk)
        if suite == "erp_json":
            sizes.add(kk[1])
        out.append(it)
        if len(out) == k:
            return out
    for it in train:                     # fall back: fill with the next unused examples
        if it not in out:
            out.append(it)
        if len(out) == k:
            break
    return out


def user_text(suite, prompt):
    """The suite prompt minus its trailing completion cue, which belongs to the raw-completion format."""
    p = prompt
    for cue in ("JSON:\n", "SQL:\n", "Reply:\n", "Routing JSON:\n"):
        if p.endswith(cue):
            p = p[: -len(cue)].rstrip()
    return p


def strong_messages(suite, shots, prompt, system=None):
    msgs = [{"role": "system", "content": system or SYSTEM[suite]}]
    for s in shots:
        msgs += [{"role": "user", "content": user_text(suite, s["prompt"])},
                 {"role": "assistant", "content": s["target"].strip()}]
    msgs.append({"role": "user", "content": user_text(suite, prompt)})
    return msgs


if __name__ == "__main__":
    from suites import load_suite
    for s in SYSTEM:
        tr, _ = load_suite(s)
        print(s, [json.dumps(x["target"][:60]) for x in pick_examples(s, tr)])
