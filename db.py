"""All database access lives here, so moving to MySQL only touches this file."""

import os
import re
import sqlite3
from contextlib import closing

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "store.db")

STOP_WORDS = {"a", "an", "the", "some", "any", "for", "with", "and", "or", "of", "me", "product", "item"}

def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def _all_products():
    sql = """
        SELECT p.id, p.name, p.category, p.price, p.description, p.is_organic,
               ROUND(COALESCE(AVG(r.rating), 0), 2) AS rating, COUNT(r.id) AS reviews
        FROM products p LEFT JOIN reviews r ON r.product_id = p.id
        GROUP BY p.id
    """
    with closing(_connect()) as conn:
        return [{**dict(row), "is_organic": bool(row["is_organic"])} for row in conn.execute(sql)]

def categories():
    with closing(_connect()) as conn:
        return [r[0] for r in conn.execute("SELECT DISTINCT category FROM products ORDER BY category")]

def _normalise(text):
    return " " + " ".join(re.findall(r"[a-z0-9&]+", text.lower()))

def _terms(keywords):
    words = [w for w in _normalise(keywords).split() if w not in STOP_WORDS]
    # crude singular form, so "almonds" also finds "almond"
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]

def search_products(keywords="", category_list=None, max_price=None, min_rating=None,
                    organic=None, sort_by="rating", limit=6):
    """Word-by-word search. Price, rating and organic filters are never silently dropped."""
    text = keywords.lower()
    if organic is None and "organic" in text:
        organic = not re.search(r"\bnon[- ]?organic\b", text)
    terms = _terms(re.sub(r"\b(non[- ]?)?organic\b", " ", text))
    wanted = {c.lower() for c in category_list or []}

    matches = []
    for p in _all_products():
        if wanted and p["category"] not in wanted:
            continue
        haystack = _normalise(f"{p['name']} {p['category']} {p['description']}")
        name = _normalise(p["name"])
        hit = [t for t in terms if f" {t}" in haystack]   # match from the start of a word
        if terms and not hit:
            continue
        score = len(hit) * 10 + sum(f" {t}" in name for t in terms)
        matches.append((score, len(hit) == len(terms), p))

    note = ""
    if any(full for _, full, _ in matches):
        matches = [m for m in matches if m[1]]
    elif matches:
        note = "No product matches every keyword. These are partial matches, so say that."

    def passes(p):
        return ((max_price is None or p["price"] <= max_price)
                and (min_rating is None or p["rating"] >= min_rating)
                and (organic is None or p["is_organic"] == organic))

    order = {
        "rating": lambda m: (-m[0], -m[2]["rating"], m[2]["price"]),
        "price_low": lambda m: (-m[0], m[2]["price"]),
        "price_high": lambda m: (-m[0], -m[2]["price"]),
    }.get(sort_by) or (lambda m: (-m[0], -m[2]["rating"]))
    matches.sort(key=order)

    results = [p for _, _, p in matches if passes(p)]
    if not results and matches:
        note = "Nothing passes the filters. These are the closest items WITHOUT the filters; say which filter failed."
        results = [p for _, _, p in matches][:3]
    elif not matches:
        note = "The store has nothing like this."

    return {"total_found": len(results), "note": note, "products": results[:limit]}

def get_products(product_ids):
    by_id = {p["id"]: p for p in _all_products()}
    return [by_id[i] for i in product_ids if i in by_id]

def get_reviews(product_id, limit=3):
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT rating, review_text FROM reviews WHERE product_id = ? ORDER BY rating LIMIT 50",
            (product_id,),
        ).fetchall()
    # always include the lowest rating so the summary is not one-sided
    picked = rows if len(rows) <= limit else [rows[0], *rows[-(limit - 1):]]
    return [{"rating": r["rating"], "text": r["review_text"]} for r in picked]

def place_order(lines):
    """lines: [(product_id, quantity)]. Saves all lines or none. Returns the order row IDs."""
    with closing(_connect()) as conn:
        columns = [c[1] for c in conn.execute("PRAGMA table_info(orders)")]
        if "quantity" not in columns:
            conn.execute("ALTER TABLE orders ADD COLUMN quantity INTEGER NOT NULL DEFAULT 1")
        with conn:   # one transaction
            ids = []
            for product_id, quantity in lines:
                row = conn.execute("SELECT name, price FROM products WHERE id = ?", (product_id,)).fetchone()
                if row is None:
                    raise ValueError(f"Unknown product ID {product_id}")
                cur = conn.execute(
                    "INSERT INTO orders (product_id, product_name, price, quantity) VALUES (?, ?, ?, ?)",
                    (product_id, row["name"], row["price"], quantity),
                )
                ids.append(cur.lastrowid)
    return ids