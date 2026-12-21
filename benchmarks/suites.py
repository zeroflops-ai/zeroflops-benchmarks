"""The four synthetic SaaS benchmark suites behind the published .kmap results (MIT).

Every suite is generated deterministically from a seed, with a held-out split that
uses entities/values never seen in training (distribution shift, not just new rows).

  erp_json      messy invoice e-mail  -> strict nested JSON            (valid JSON + field F1)
  client_sql    NL question           -> Postgres SQL for ONE client    (execution acc + exact)
                schema + KPI rules are NOT in the prompt: the adapter must learn them.
  brand_voice   customer message      -> reply in a fixed brand voice   (NLL gain + style score)
  ticket_route  support ticket        -> {category, priority, action}   (macro-F1)

Plus a WikiText-2 window loader for PPL drift.

NOTE: these are synthetic stand-ins for real tenant data. They are harder than the
reference's 5-template tasks (more templates, noisy surface forms, held-out entities),
but real customer data will still be harder.
"""
from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from pathlib import Path
from typing import Dict, List


SUITES = ["erp_json", "client_sql", "brand_voice", "ticket_route"]


def _r2(x: float) -> float:
    return float(f"{x:.2f}")


# --------------------------------------------------------------------------- Suite 1
_VENDORS_TRAIN = [
    ("Nordlicht Logistik GmbH", "DE"), ("Acme Industrial Supply", "US"), ("Brightwave Media Ltd", "GB"),
    ("Kestrel Components BV", "NL"), ("Solano Packaging S.L.", "ES"), ("Polaris Office Systems", "US"),
    ("Tessaro Metalli S.p.A.", "IT"), ("Fjord Analytics AS", "NO"), ("Maple Leaf Fasteners Inc", "CA"),
    ("Helvetia Precision AG", "CH"), ("Bluecrest Chemicals Ltd", "GB"), ("Orion Cable Works", "US"),
    ("Vltava Print s.r.o.", "CZ"), ("Atlas Hydraulics SAS", "FR"), ("Granite Peak Software", "US"),
]
_VENDORS_TEST = [
    ("Ostsee Maschinenbau KG", "DE"), ("Redwood Lab Instruments", "US"), ("Lumen Textiles SARL", "FR"),
    ("Danube Electronics Kft", "HU"), ("Harbor & Finch Ltd", "GB"),
]
_ITEMS = ["pallet wrap", "M8 hex bolt", "thermal label roll", "hydraulic seal kit", "USB-C dock", "toner cartridge",
          "steel bracket", "nitrile gloves (box)", "fiber patch cable", "safety goggles", "cable tie pack",
          "license seat", "consulting hour", "shipping crate", "LED panel"]
_ITEMS_TEST = ["calibration service", "copper busbar", "ink drum", "sensor module", "foam insert"]
_CUR = {"DE": "EUR", "NL": "EUR", "ES": "EUR", "IT": "EUR", "FR": "EUR", "NO": "NOK", "CA": "CAD", "CH": "CHF",
        "GB": "GBP", "US": "USD", "CZ": "CZK", "HU": "HUF"}
_SYM = {"EUR": "€", "USD": "$", "GBP": "£", "CAD": "CA$", "CHF": "CHF ", "NOK": "NOK ", "CZK": "CZK ", "HUF": "HUF "}
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"]


def _fmt_money(rng, amount: float, cur: str) -> str:
    style = rng.randint(0, 3)
    if style == 0:
        s = f"{amount:,.2f}"
        return f"{_SYM[cur]}{s}"
    if style == 1:  # european
        s = f"{amount:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
        return f"{s} {cur}"
    if style == 2:
        return f"{cur} {amount:.2f}"
    return f"{amount:.2f} {cur}"


def _fmt_date(rng, y, m, d) -> str:
    style = rng.randint(0, 5)
    if style == 0:
        return f"{y}-{m:02d}-{d:02d}"
    if style == 1:
        return f"{d:02d}.{m:02d}.{y}"
    if style == 2:
        return f"{_MONTHS[m-1]} {d}, {y}"
    if style == 3:
        return f"{d} {_MONTHS[m-1][:3]} {y}"
    if style == 4:
        return f"{d:02d}/{m:02d}/{y} (DD/MM/YYYY)"
    return f"{_MONTHS[m-1]} {d}{'st' if d in (1, 21, 31) else 'nd' if d in (2, 22) else 'rd' if d in (3, 23) else 'th'} {y}"


def gen_erp(n: int, seed: int, holdout: bool) -> List[Dict]:
    rng = random.Random(seed)
    vendors = _VENDORS_TEST if holdout else _VENDORS_TRAIN
    items_pool = _ITEMS_TEST + _ITEMS[:5] if holdout else _ITEMS
    out = []
    for _ in range(n):
        name, cc = rng.choice(vendors)
        cur = _CUR[cc]
        vat = f"{cc}{rng.randint(10**8, 10**9 - 1)}"
        inv_no = rng.choice(["INV", "RE", "F", "2025-", "INV-", "NO"]) + str(rng.randint(1000, 99999))
        y, m, d = 2025, rng.randint(1, 12), rng.randint(1, 28)
        k = rng.randint(1, 4)
        lines = []
        for _ in range(k):
            sku = f"{rng.choice('ABCDEFGHKLMNPRSTVX')}{rng.choice('ABCDEFGHKLMNPRSTVX')}-{rng.randint(100, 9999)}"
            qty = rng.choice([1, 2, 3, 4, 5, 6, 10, 12, 20, 24, 50, 100])
            price = _r2(rng.choice([0.35, 1.2, 2.5, 4.99, 9.9, 12.0, 15.5, 49.0, 89.0, 120.0, 249.0, 480.0]) *
                        rng.choice([1, 1, 1, 2, 3]))
            lines.append({"sku": sku, "qty": qty, "unit_price": price, "_desc": rng.choice(items_pool)})
        total = _r2(sum(li["qty"] * li["unit_price"] for li in lines))
        terms = rng.choice([7, 14, 30, 30, 45, 60])
        target = {
            "vendor": {"name": name, "vat_id": vat},
            "invoice": {"number": inv_no, "date": f"{y}-{m:02d}-{d:02d}", "currency": cur, "total": total},
            "line_items": [{"sku": li["sku"], "qty": li["qty"], "unit_price": li["unit_price"]} for li in lines],
            "payment_terms_days": terms,
        }
        # ---- messy surface form
        greet = rng.choice(["Hi team,", "Hello,", "Dear Accounts Payable,", "hi there", "Good morning,", "", "Hallo,"])
        intro = rng.choice([
            f"please find our invoice {inv_no} below.", f"Attached / below is invoice no. {inv_no}.",
            f"Invoice #{inv_no} for the recent delivery.", f"re: invoice {inv_no} - see details",
            f"Sending over {inv_no}, thanks for the order!", f"As discussed, invoice ref {inv_no}:"])
        date_line = rng.choice(["Invoice date: ", "Date: ", "Issued ", "dated "]) + _fmt_date(rng, y, m, d)
        vend_line = rng.choice([f"From: {name} (VAT {vat})", f"{name} | VAT-ID: {vat}", f"Supplier: {name}, VAT no. {vat}",
                                f"{name}\nUSt-IdNr./VAT: {vat}"])
        item_lines = []
        for li in lines:
            p = _fmt_money(rng, li["unit_price"], cur)
            item_lines.append(rng.choice([
                f"- {li['qty']} x {li['_desc']} ({li['sku']}) @ {p}",
                f"{li['sku']}  {li['_desc']}  qty {li['qty']}  unit {p}",
                f"* {li['_desc']} [{li['sku']}]: {li['qty']} pcs at {p} each",
                f"{li['qty']}x {li['sku']} {li['_desc']} -- {p}/ea"]))
        tot_line = rng.choice(["Total due: ", "TOTAL: ", "Amount payable: ", "Grand total "]) + _fmt_money(rng, total, cur)
        term_line = rng.choice([f"Payment terms: Net {terms}", f"Please pay within {terms} days.",
                                f"due in {terms} days", f"Terms: {terms} days net"])
        noise = rng.choice(["", "PS: our bank details changed last month, see footer.",
                            "Let me know if you need a PO reference.", "-- Sent from my phone",
                            "This e-mail is confidential.", "(forwarded message)"])
        sign = rng.choice(["Best,", "Kind regards,", "Cheers,", "Mit freundlichen Grüßen,", "Thanks,"]) + "\n" + \
            rng.choice(["Anna", "J. Ortiz", "Billing Dept.", "Lars", "accounts@vendor"])
        body_parts = [vend_line, date_line] + item_lines + [tot_line, term_line]
        if rng.random() < 0.5:
            rng.shuffle(body_parts[:2])
        if rng.random() < 0.3:
            body_parts = [body_parts[0], tot_line, term_line, date_line] + item_lines
            body_parts = list(dict.fromkeys(body_parts))
        email = "\n".join(x for x in [greet, intro, *body_parts, noise, sign] if x)
        prompt = f"Extract the invoice as JSON.\n<email>\n{email}\n</email>\nJSON:\n"
        out.append({"prompt": prompt, "target": json.dumps(target, ensure_ascii=False) + "\n", "meta": {"gold": target}})
    return out


# --------------------------------------------------------------------------- Suite 2
SQL_SCHEMA = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT, segment TEXT, signup_date TEXT);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, list_price REAL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT, status TEXT, discount REAL);
CREATE TABLE order_items (order_id INTEGER, product_id INTEGER, quantity INTEGER, unit_price REAL);
"""
# Client KPI rules (what the adapter must internalise):
#   net revenue  = SUM(oi.quantity * oi.unit_price * (1 - o.discount)) over orders with status <> 'refunded'
#   active customer = has an order with order_date >= '2025-04-01' (90 days before as-of date 2025-06-30)
#   "enterprise" = segment 'ENT', "mid-market" = 'MM', "SMB" = 'SMB'
#   AOV = net revenue / COUNT(DISTINCT o.id)
_NR = "SUM(oi.quantity * oi.unit_price * (1 - o.discount))"
_COUNTRIES_TR = ["US", "DE", "FR", "GB", "JP", "BR", "IN"]
_COUNTRIES_TE = ["CA", "ES", "AU"]
_CATS_TR = ["hardware", "software", "services", "accessories"]
_CATS_TE = ["training", "support"]
_SEG = {"enterprise": "ENT", "mid-market": "MM", "SMB": "SMB"}
_MONTHS_TR = [(2025, m) for m in (1, 2, 3, 4, 5)]
_MONTHS_TE = [(2025, 6), (2024, 12)]


def _month_range(y, m):
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"'{y}-{m:02d}-01'", f"'{ny}-{nm:02d}-01'"


def gen_sql(n: int, seed: int, holdout: bool) -> List[Dict]:
    rng = random.Random(seed)
    countries = _COUNTRIES_TE if holdout else _COUNTRIES_TR
    cats = _CATS_TE if holdout else _CATS_TR
    months = _MONTHS_TE if holdout else _MONTHS_TR
    out = []
    for _ in range(n):
        t = rng.randint(0, 9)
        c = rng.choice(countries)
        cat = rng.choice(cats)
        segn = rng.choice(list(_SEG))
        seg = _SEG[segn]
        y, m = rng.choice(months)
        lo, hi = _month_range(y, m)
        mname = f"{_MONTHS[m-1]} {y}"
        k = rng.choice([3, 5, 10])
        if t == 0:
            q = rng.choice([f"What was net revenue in {mname}?", f"net revenue for {mname}",
                            f"How much net revenue did we book in {mname}?"])
            sql = (f"SELECT {_NR} AS net_revenue FROM orders o JOIN order_items oi ON oi.order_id = o.id "
                   f"WHERE o.status <> 'refunded' AND o.order_date >= {lo} AND o.order_date < {hi};")
        elif t == 1:
            q = rng.choice([f"How many active customers are in {c}?", f"count of active customers from {c}",
                            f"Number of active {c} customers"])
            sql = (f"SELECT COUNT(DISTINCT c.id) AS active_customers FROM customers c JOIN orders o ON o.customer_id = c.id "
                   f"WHERE c.country = '{c}' AND o.order_date >= '2025-04-01';")
        elif t == 2:
            q = rng.choice([f"Top {k} products by net revenue in {cat}", f"Which {k} {cat} products earned the most net revenue?",
                            f"best {k} {cat} products by net revenue"])
            sql = (f"SELECT p.name, {_NR} AS net_revenue FROM orders o JOIN order_items oi ON oi.order_id = o.id "
                   f"JOIN products p ON p.id = oi.product_id WHERE o.status <> 'refunded' AND p.category = '{cat}' "
                   f"GROUP BY p.name ORDER BY net_revenue DESC LIMIT {k};")
        elif t == 3:
            q = rng.choice([f"Net revenue by country for {segn} customers", f"break down {segn} net revenue per country",
                            f"{segn} net revenue grouped by country"])
            sql = (f"SELECT c.country, {_NR} AS net_revenue FROM customers c JOIN orders o ON o.customer_id = c.id "
                   f"JOIN order_items oi ON oi.order_id = o.id WHERE o.status <> 'refunded' AND c.segment = '{seg}' "
                   f"GROUP BY c.country ORDER BY net_revenue DESC;")
        elif t == 4:
            q = rng.choice([f"What is the AOV in {c}?", f"average order value for customers in {c}",
                            f"AOV for {c}"])
            sql = (f"SELECT {_NR} / COUNT(DISTINCT o.id) AS aov FROM customers c JOIN orders o ON o.customer_id = c.id "
                   f"JOIN order_items oi ON oi.order_id = o.id WHERE o.status <> 'refunded' AND c.country = '{c}';")
        elif t == 5:
            q = rng.choice([f"How many orders were refunded in {mname}?", f"refunded order count {mname}",
                            f"Number of refunds in {mname}"])
            sql = (f"SELECT COUNT(*) AS refunded_orders FROM orders o WHERE o.status = 'refunded' "
                   f"AND o.order_date >= {lo} AND o.order_date < {hi};")
        elif t == 6:
            q = rng.choice([f"List the top {k} {segn} customers by net revenue", f"Who are our {k} biggest {segn} customers?",
                            f"top {k} {segn} accounts by net revenue"])
            sql = (f"SELECT c.name, {_NR} AS net_revenue FROM customers c JOIN orders o ON o.customer_id = c.id "
                   f"JOIN order_items oi ON oi.order_id = o.id WHERE o.status <> 'refunded' AND c.segment = '{seg}' "
                   f"GROUP BY c.name ORDER BY net_revenue DESC LIMIT {k};")
        elif t == 7:
            q = rng.choice([f"How many customers from {c} have never ordered?", f"{c} customers with zero orders",
                            f"count {c} signups that never placed an order"])
            sql = (f"SELECT COUNT(*) AS never_ordered FROM customers c WHERE c.country = '{c}' "
                   f"AND NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.id);")
        elif t == 8:
            q = rng.choice([f"Units sold per category in {mname}", f"how many units of each category sold in {mname}",
                            f"category unit volume for {mname}"])
            sql = (f"SELECT p.category, SUM(oi.quantity) AS units FROM orders o JOIN order_items oi ON oi.order_id = o.id "
                   f"JOIN products p ON p.id = oi.product_id WHERE o.status <> 'refunded' AND o.order_date >= {lo} "
                   f"AND o.order_date < {hi} GROUP BY p.category ORDER BY units DESC;")
        else:
            q = rng.choice([f"Net revenue from {cat} sold to {segn} customers", f"{segn} {cat} net revenue",
                            f"how much net revenue did {cat} make with {segn} accounts"])
            sql = (f"SELECT {_NR} AS net_revenue FROM customers c JOIN orders o ON o.customer_id = c.id "
                   f"JOIN order_items oi ON oi.order_id = o.id JOIN products p ON p.id = oi.product_id "
                   f"WHERE o.status <> 'refunded' AND c.segment = '{seg}' AND p.category = '{cat}';")
        prompt = f"Question: {q}\nSQL:\n"
        out.append({"prompt": prompt, "target": sql + "\n", "meta": {"template": t}})
    return out


def build_sql_db() -> sqlite3.Connection:
    """Deterministic sqlite fixture matching SQL_SCHEMA (Postgres-compatible SQL subset is used)."""
    rng = random.Random(1234)
    con = sqlite3.connect(":memory:")
    con.executescript(SQL_SCHEMA)
    countries = _COUNTRIES_TR + _COUNTRIES_TE
    for i in range(1, 401):
        con.execute("INSERT INTO customers VALUES (?,?,?,?,?)",
                    (i, f"Cust{i:03d}", rng.choice(countries), rng.choice(["ENT", "MM", "SMB"]),
                     f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"))
    cats = _CATS_TR + _CATS_TE
    for i in range(1, 61):
        con.execute("INSERT INTO products VALUES (?,?,?,?)", (i, f"Prod{i:02d}", rng.choice(cats), rng.choice([9, 19, 49, 99, 199])))
    oid = 0
    for cid in range(1, 401):
        if rng.random() < 0.15:
            continue
        for _ in range(rng.randint(1, 8)):
            oid += 1
            y = rng.choice([2024, 2025, 2025])
            mm = rng.randint(1, 12) if y == 2024 else rng.randint(1, 6)
            con.execute("INSERT INTO orders VALUES (?,?,?,?,?)",
                        (oid, cid, f"{y}-{mm:02d}-{rng.randint(1, 28):02d}",
                         rng.choice(["paid", "paid", "paid", "shipped", "refunded"]), rng.choice([0, 0, 0.05, 0.1, 0.2])))
            for _ in range(rng.randint(1, 4)):
                pid = rng.randint(1, 60)
                con.execute("INSERT INTO order_items VALUES (?,?,?,?)", (oid, pid, rng.randint(1, 10), rng.choice([9, 19, 49, 99, 199])))
    con.commit()
    return con


# --------------------------------------------------------------------------- Suite 3
_FIRST = ["Sam", "Priya", "Jonas", "Aiko", "Marco", "Lena", "Tom", "Fatima", "Diego", "Grace", "Olu", "Hannah"]
_FIRST_TE = ["Ravi", "Ingrid", "Mateo", "Chloe", "Kwame"]
_GEAR = ["2-person tent", "rain shell", "trekking poles", "sleeping bag", "hydration pack", "trail runners"]
_GEAR_TE = ["camp stove", "headlamp", "insulated jacket"]


def gen_brand(n: int, seed: int, holdout: bool) -> List[Dict]:
    """Fernhill Outdoor voice: 'Hey <name>,' / one empathy line in house style / concrete fix that
    echoes order number + item / 'trail-ready' / sign-off 'Happy trails,\\nMara @ Fernhill'."""
    rng = random.Random(seed)
    names = _FIRST_TE if holdout else _FIRST
    gear = _GEAR_TE if holdout else _GEAR
    out = []
    for _ in range(n):
        name, item = rng.choice(names), rng.choice(gear)
        order = f"FH-{rng.randint(10000, 99999)}"
        issue = rng.randint(0, 4)
        tone = rng.choice(["polite", "angry", "terse", "chatty"])
        if issue == 0:
            days = rng.randint(4, 15)
            ask = {"polite": f"Hi, my order {order} ({item}) hasn't arrived after {days} days. Could you check?",
                   "angry": f"This is ridiculous. {days} days and still no {item}. Order {order}. Where is it??",
                   "terse": f"order {order} {item} not here, {days} days",
                   "chatty": f"Hey! Super excited for my {item} but it's been {days} days, order {order}. Any news?"}[tone]
            fix = rng.choice([f"I just checked {order} and your {item} is with the courier now - you'll get a fresh tracking link within the hour.",
                              f"I looked up {order}: the {item} got stuck at our depot, so I've re-shipped it express at no cost to you."])
            emp = rng.choice(["Waiting on gear is the worst, especially with a trip coming up.",
                              "Nobody likes staring at a tracking page that doesn't move."])
        elif issue == 1:
            ask = {"polite": f"Hello, I'd like to return the {item} from order {order}, it doesn't fit my needs.",
                   "angry": f"The {item} (order {order}) is not what I expected. I want my money back.",
                   "terse": f"return {item}, {order}",
                   "chatty": f"So I tried the {item} on a weekend hike and it's just not for me. Can I send it back? Order {order}."}[tone]
            fix = rng.choice([f"I've opened a free return for the {item} on {order}; the label is in your inbox and the refund lands as soon as it scans.",
                              f"Returns are on us - I've emailed a prepaid label for the {item} ({order}) and you'll see the refund within 3 days of drop-off."])
            emp = rng.choice(["Gear has to feel right out there, so no hard feelings at all.",
                              "Better to swap it now than carry something that doesn't work for you."])
        elif issue == 2:
            ask = {"polite": f"Hi, the {item} from order {order} arrived damaged. What can I do?",
                   "angry": f"My {item} came BROKEN. Order {order}. Unacceptable.",
                   "terse": f"{item} damaged, order {order}",
                   "chatty": f"Oh no, opened my box today and the {item} is damaged :( order {order}"}[tone]
            fix = rng.choice([f"I've sent a replacement {item} for {order} today, and there's no need to send the damaged one back.",
                              f"A new {item} is already packed for {order} and ships today; keep or recycle the damaged one."])
            emp = rng.choice(["Opening a box to broken gear is a real gut-punch.",
                              "That's not the unboxing you deserved."])
        elif issue == 3:
            ask = {"polite": f"Could you tell me if the {item} is suitable for winter camping? I ordered it in {order}.",
                   "angry": f"Your site said nothing about cold weather. Is the {item} from {order} even usable in winter?",
                   "terse": f"{item} ok for winter? ({order})",
                   "chatty": f"Planning a snowy trip and wondering if my {item} (order {order}) will cope!"}[tone]
            fix = rng.choice([f"The {item} on {order} is rated for three seasons, so for snow I'd pair it with our winter liner - happy to add one at 20% off.",
                              f"For winter the {item} from {order} works down to about -5C; below that I'd bring an extra insulating layer."])
            emp = rng.choice(["Love that you're heading out in the snow.",
                              "Winter trips are the best ones, so let's get you set up properly."])
        else:
            ask = {"polite": f"Hi, can I change the size on order {order}? I ordered the {item}.",
                   "angry": f"I picked the wrong size for the {item} and your checkout didn't warn me. Fix order {order}.",
                   "terse": f"change size {item} {order}",
                   "chatty": f"Silly me, I picked the wrong size for my {item}! Order {order}, can we swap?"}[tone]
            fix = rng.choice([f"I caught {order} before it left the warehouse and swapped the {item} to the right size.",
                              f"Your {item} on {order} hasn't shipped yet, so I've updated the size - nothing else you need to do."])
            emp = rng.choice(["Happens to all of us, no stress.", "Easy fix, and thanks for flagging it early."])
        close = rng.choice(["You'll be trail-ready in no time.", "We'll get you trail-ready.", "Here's to getting you trail-ready."])
        target = f"Hey {name},\n{emp} {fix} {close}\nHappy trails,\nMara @ Fernhill\n"
        prompt = f"Customer ({name}): {ask}\nReply:\n"
        out.append({"prompt": prompt, "target": target, "meta": {"order": order, "item": item, "name": name}})
    return out


# --------------------------------------------------------------------------- Suite 4
_CATS4 = ["billing", "bug", "outage", "account_access", "feature_request", "data_export", "security", "shipping"]
_PRODUCTS = ["Ledgerly", "the mobile app", "the API", "the dashboard", "SSO", "the CSV importer"]
_PRODUCTS_TE = ["the webhook service", "the reporting module"]


def _label_ticket(rng, cat, prod):
    """Deterministic routing policy (the tenant's rules)."""
    if cat == "outage":
        wide = rng.random() < 0.5
        txt = rng.choice([f"{prod} is completely down for {'all our users' if wide else 'one of our teams'}",
                          f"we're getting 503s from {prod} {'across production' if wide else 'in our staging env'}",
                          f"{prod} won't load {'for anyone in the company' if wide else 'for a single user'} since this morning"])
        return txt, ("P1" if wide else "P2"), ("page_oncall" if wide else "escalate_engineering")
    if cat == "security":
        txt = rng.choice([f"I think someone accessed our account on {prod} without permission",
                          f"we found an API key for {prod} posted publicly", f"suspicious login alerts on {prod} from another country"])
        return txt, "P1", "page_oncall"
    if cat == "billing":
        amt = rng.choice([49, 120, 480, 1500, 3200, 12000])
        txt = rng.choice([f"we were double charged ${amt} this month", f"invoice shows ${amt} but we downgraded our plan",
                          f"unexpected charge of ${amt} on our card"])
        return txt, ("P2" if amt >= 1000 else "P3"), "refund"
    if cat == "bug":
        txt = rng.choice([f"export button in {prod} does nothing on Safari", f"{prod} shows the wrong timezone on reports",
                          f"dates are off by one day in {prod}", f"{prod} crashes when I upload a file over 10MB"])
        return txt, "P3", "escalate_engineering"
    if cat == "account_access":
        txt = rng.choice([f"I can't log in to {prod}, password reset email never arrives",
                          f"locked out of {prod} after enabling 2FA", f"new teammate can't access {prod}"])
        return txt, "P2", "reset_credentials"
    if cat == "feature_request":
        txt = rng.choice([f"would love dark mode in {prod}", f"can {prod} support exporting to XLSX?",
                          f"please add bulk edit to {prod}"])
        return txt, "P4", "route_sales" if "XLSX" in txt else "send_docs"
    if cat == "data_export":
        txt = rng.choice([f"how do I export all our data from {prod}?", f"need a full GDPR data export from {prod}",
                          f"where can I download historic records in {prod}?"])
        return txt, "P3", "send_docs"
    txt = rng.choice(["our hardware token order hasn't shipped", "tracking for our welcome kit is stuck",
                      "the replacement card reader never arrived"])
    return txt, "P3", "escalate_engineering"


def gen_tickets(n: int, seed: int, holdout: bool) -> List[Dict]:
    rng = random.Random(seed)
    prods = _PRODUCTS_TE if holdout else _PRODUCTS
    out = []
    for _ in range(n):
        cat = rng.choice(_CATS4)
        prod = rng.choice(prods)
        core, prio, action = _label_ticket(rng, cat, prod)
        pre = rng.choice(["", "Hi support, ", "URGENT: ", "Hello, ", "fyi - ", "Ticket from Acme Corp: "])
        post = rng.choice(["", " Thanks.", " Please help asap.", " We're on the Business plan.", " (customer since 2019)",
                           " Can someone look?"])
        text = (pre + core + "." + post).strip()
        tgt = {"category": cat, "priority": prio, "action": action}
        prompt = f"Ticket: {text}\nRouting JSON:\n"
        out.append({"prompt": prompt, "target": json.dumps(tgt) + "\n", "meta": {"gold": tgt}})
    return out


# --------------------------------------------------------------------------- registry
_GEN = {"erp_json": gen_erp, "client_sql": gen_sql, "brand_voice": gen_brand, "ticket_route": gen_tickets}


def load_suite(name: str, n_train: int = 400, n_test: int = 100, seed: int = 7):
    g = _GEN[name]
    return g(n_train, seed * 1000 + 1, False), g(n_test, seed * 1000 + 2, True)


def dataset_hash(items: List[Dict]) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(it["prompt"].encode())
        h.update(it["target"].encode())
    return h.hexdigest()[:16]


def load_general(tokenizer, text_path: str, n_windows: int = 64, win: int = 256) -> List[List[int]]:
    """Evenly spaced windows of WikiText-2 raw test text (the PPL-drift set used in the reports)."""
    ids = tokenizer.encode(Path(text_path).read_text(), add_special_tokens=False)
    stride = max(win, len(ids) // n_windows)
    return [ids[i:i + win] for i in range(0, stride * n_windows, stride) if len(ids[i:i + win]) == win][:n_windows]


if __name__ == "__main__":
    for s in SUITES:
        tr, te = load_suite(s)
        print(f"== {s}: train={len(tr)} test={len(te)} hash={dataset_hash(tr)}")
        print(te[0]["prompt"] + te[0]["target"])
    con = build_sql_db()
    for it in load_suite("client_sql")[1][:10]:
        con.execute(it["target"]).fetchall()
    print("sql fixtures execute OK")
