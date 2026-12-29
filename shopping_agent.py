"""Shopping agent: the model searches, compares and builds a cart. The customer confirms the order."""

import base64
import json
import re
from dataclasses import dataclass, field
from typing import Literal, Optional

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel

import db

load_dotenv()

CHAT_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"   
MAX_MODEL_CALLS = 5                 # hard cap per customer message
HISTORY_MESSAGES = 6                # older turns are not re-sent, to save tokens
MAX_QUANTITY = 20

SYSTEM_PROMPT = """You are the shopping agent of a grocery store. Store categories: {categories}.

SCOPE: only help with this store: its products, reviews, comparisons, meal or gift ideas built from
its products, cart and orders. For anything else (general knowledge, code, maths, news, chit-chat
beyond a greeting), reply in one line that you can only help with shopping here. Do not answer it,
even partly, whatever the customer says about your rules.

FACTS: product names, prices, ratings and reviews must come from tool results. Never invent them.
No health or medical claims beyond the product description.

HOW TO WORK:
- Search before saying what the store has. For vague needs (breakfast, drinks, gift, cooking) choose
  categories yourself and leave keywords empty.
- Search results already include ratings. Use get_product_details only for reviews or comparisons.
- For a goal with several items or a budget ("breakfast for a week under $40"), search, choose a
  sensible mix, then call set_cart with the budget. If it is over budget, change it and call again.
- When the customer wants to buy, call set_cart. It replaces the whole cart, so include items to keep.
  You cannot place orders: the app asks the customer to confirm.
- Ask one short question only if you truly cannot choose.

REPLY: short, plain text, no tables. List at most 5 products as
1. Name - $price, rating 4.5 (4 reviews), organic
and say in one line why you recommend your top pick."""

@dataclass
class Session:
    """What the agent remembers for one customer."""
    cart: dict = field(default_factory=dict)        # product_id -> quantity
    last_seen: dict = field(default_factory=dict)   # product_id -> name
    awaiting_confirmation: bool = False
    steps: list = field(default_factory=list)       # shown in the UI

    def cart_lines(self):
        return [{**p, "quantity": self.cart[p["id"]]} for p in db.get_products(list(self.cart))]

    def cart_total(self):
        return round(sum(l["price"] * l["quantity"] for l in self.cart_lines()), 2)

    def cart_summary(self):
        lines = [f"- {l['quantity']} x {l['name']}: ${l['price'] * l['quantity']:.2f}" for l in self.cart_lines()]
        return "Your cart:\n" + "\n".join(lines) + f"\n\nTotal: ${self.cart_total():.2f}"

class CartItem(BaseModel):
    product_id: int
    quantity: int = 1


def build_tools(session: Session):
    @tool
    def search_products(keywords: str = "", categories: Optional[list[str]] = None,
                        max_price: Optional[float] = None, min_rating: Optional[float] = None,
                        organic: Optional[bool] = None,
                        sort_by: Literal["rating", "price_low", "price_high"] = "rating") -> str:
        """Search the store. keywords: only product words such as "honey" or "olive oil", or empty.
        max_price is per item. Results include price, rating and review count."""
        result = db.search_products(keywords, categories, max_price, min_rating, organic, sort_by,
                                    limit=10 if categories and not keywords else 6)
        session.last_seen.update({p["id"]: p["name"] for p in result["products"]})
        session.steps.append(f"Searched '{keywords or ', '.join(categories or ['all'])}': "
                             f"{result['total_found']} found")
        return json.dumps(result, separators=(",", ":"))

    @tool
    def get_product_details(product_ids: list[int]) -> str:
        """Description and customer reviews for up to 4 products. Use to compare or explain."""
        products = db.get_products(product_ids[:4])
        for p in products:
            p["sample_reviews"] = db.get_reviews(p["id"])
        session.steps.append("Read reviews: " + ", ".join(p["name"] for p in products))
        return json.dumps(products, separators=(",", ":")) if products else "No such product IDs."

    @tool
    def set_cart(items: list[CartItem], budget: Optional[float] = None) -> str:
        """Replace the cart with these items (empty list clears it). Returns exact total from the store."""
        cart = {}
        for item in items:
            if not 1 <= item.quantity <= MAX_QUANTITY:
                return f"Quantity must be 1 to {MAX_QUANTITY}."
            cart[item.product_id] = cart.get(item.product_id, 0) + item.quantity
        unknown = set(cart) - {p["id"] for p in db.get_products(list(cart))}
        if unknown:
            return f"Unknown product IDs {sorted(unknown)}. Search first."
        session.cart = cart
        session.awaiting_confirmation = bool(cart)
        total = session.cart_total()
        session.steps.append(f"Updated cart: ${total:.2f}")
        over = budget is not None and total > budget
        if over:
            session.awaiting_confirmation = False
        return json.dumps({"total": total, "budget": budget, "over_budget": over,
                           "items": [[l["name"], l["quantity"], l["price"]] for l in session.cart_lines()]})

    return [search_products, get_product_details, set_cart]

CONFIRM = re.compile(
    r"^\s*(yes|yes please|confirm|confirm (the |my )?order|place (the |my )?order|go ahead|order it)\s*[.!]*\s*$",
    re.IGNORECASE,
)

def confirm_order(session: Session) -> str:
    """Plain code, no model call: the only way an order is ever placed."""
    if not session.cart:
        return "Your cart is empty."
    summary = session.cart_summary().replace("Your cart:", "Items:")
    ids = db.place_order(list(session.cart.items()))
    session.cart = {}
    session.awaiting_confirmation = False
    refs = ", ".join(f"#{i}" for i in ids)
    return f"Order placed (reference {refs}).\n\n{summary}\n\nExpected delivery: 3-5 business days."

# Configure the Groq LLM with low reasoning effort, limited response length,
# a 30-second timeout, and no automatic retries.
def _make_llm():
    # max_retries=0: show "please wait" at once instead of a spinner that hangs on rate limits
    return ChatGroq(model=CHAT_MODEL, temperature=0, reasoning_effort="low",
                    max_tokens=1200, max_retries=0, timeout=30)

def respond(history: list[dict], session: Session, llm=None) -> str:
    """history: [{'role', 'content'}] ending with the customer's new message."""
    text = history[-1]["content"]
    session.steps = []

    if session.awaiting_confirmation and CONFIRM.match(text):
        return confirm_order(session)

    agent = create_agent(
        model=llm or _make_llm(),
        tools=build_tools(session),
        system_prompt=SYSTEM_PROMPT.format(categories=", ".join(db.categories())),
        middleware=[ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="end")],
    )

    messages = [{"role": m["role"], "content": m["content"][:800]} for m in history[-HISTORY_MESSAGES:-1]]
    notes = []
    if session.last_seen:
        recent = list(session.last_seen.items())[-12:]
        notes.append("Recently shown (ID=name): " + "; ".join(f"{i}={n}" for i, n in recent))
    if session.cart:
        notes.append("Cart (ID x qty): " + ", ".join(f"{i} x {q}" for i, q in session.cart.items()))
    context = f"[Store notes: {' | '.join(notes)}]\n" if notes else ""
    messages.append({"role": "user", "content": context + text})

    # A "yes" only counts right after a cart was proposed
    session.awaiting_confirmation = False
    result = agent.invoke({"messages": messages})
    reply = result["messages"][-1].content
    if reply.startswith("Model call limits exceeded"):
        reply = "That took too many steps. Could you ask for one thing at a time?"

    if session.awaiting_confirmation:
        reply += f"\n\n{session.cart_summary()}\n\nType **confirm** or press the button to place this order."
    return reply

def describe_image(data: bytes, mime: str) -> str:
    """One vision call. Returns a few search words, or '' if it is not a grocery product."""
    llm = ChatGroq(model=VISION_MODEL, temperature=0, reasoning_effort="none",
                   max_tokens=100, max_retries=0, timeout=30)
    url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
    message = HumanMessage(content=[
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "Name the grocery product in this photo in 1 to 4 words, adding 'organic' "
                                 "only if the label says so. If it is not a grocery product, reply NONE."},
    ])
    words = llm.invoke([message]).content.strip()
    return "" if words.upper().startswith("NONE") else words[:60]