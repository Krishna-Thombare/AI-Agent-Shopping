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

