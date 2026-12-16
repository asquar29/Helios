"""Knowledge base and retrieval.

The agent never answers product questions from memory. It searches here, and
what it finds is what it is allowed to say. That is our main defence against
hallucination.

I used BM25 (a classic keyword ranker) instead of embeddings for now. For a
catalog this small it's fast, free, runs offline, and is easy to explain. The
`search()` interface is deliberately tiny, so in step 7 we can drop in an
embedding retriever and benchmark the two against each other.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

HERE = Path(__file__).parent
STOPWORDS = {"a", "an", "the", "is", "are", "of", "to", "and", "or", "in", "on", "for", "it", "do", "does",
             "i", "my", "me", "we", "you", "your", "can", "will", "what", "how", "this", "that", "with"}


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    # Very light stemming (panels -> panel) is enough to catch plurals.
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]


@dataclass
class Chunk:
    id: str
    kind: str                       # product | faq | playbook | policy
    title: str
    text: str
    product_id: Optional[str] = None


def money(n: int) -> str:
    return f"Rs {n:,}"


class KnowledgeBase:
    def __init__(self, products_path=HERE / "products.json", knowledge_path=HERE / "knowledge.json"):
        with open(products_path, encoding="utf-8") as f:
            self.catalog = json.load(f)
        with open(knowledge_path, encoding="utf-8") as f:
            extra = json.load(f)

        self.products: dict[str, dict] = {p["id"]: p for p in self.catalog["products"]}
        self.policies: dict = self.catalog.get("policies", {})
        self.chunks: list[Chunk] = self._build_chunks(extra["entries"])
        self._index()

    # ------------------------------------------------------------ building
    def _build_chunks(self, entries: list[dict]) -> list[Chunk]:
        chunks = []
        for p in self.products.values():
            parts = [f"{p['id']}: {p['name']}.", f"Price {money(p['price_inr'])}."]
            if p.get("capacity_kw"):
                parts.append(f"Capacity {p['capacity_kw']} kW.")
            parts.append("Includes battery backup." if p.get("battery") else "No battery.")
            if p.get("ideal_monthly_bill_inr"):
                lo, hi = p["ideal_monthly_bill_inr"]
                parts.append(f"Suits a monthly electricity bill of {money(lo)} to {money(hi)}.")
            if p.get("roof_area_sqft_needed"):
                parts.append(f"Needs about {p['roof_area_sqft_needed']} sq ft of roof.")
            if p.get("warranty_panels_years"):
                parts.append(f"Panel warranty {p['warranty_panels_years']} years, inverter warranty "
                             f"{p['warranty_inverter_years']} years.")
            if p.get("notes"):
                parts.append(p["notes"] + ".")
            chunks.append(Chunk(f"prod-{p['id']}", "product", p["name"], " ".join(parts), p["id"]))

        for faq in self.catalog.get("faqs", []):
            chunks.append(Chunk(f"faq-{len(chunks)}", "faq", faq["q"], f"{faq['q']} {faq['a']}"))
        for e in entries:
            chunks.append(Chunk(e["id"], e["kind"], e["topic"], f"{e['topic']}. {e['text']}"))
        if self.policies:
            chunks.append(Chunk("policy-main", "policy", "Business policies",
                                f"Agent discount limit {self.policies.get('max_agent_discount_pct')} percent. "
                                f"Token amount {money(self.policies.get('token_amount_inr', 0))}. "
                                f"{self.policies.get('subsidy_note', '')}"))
        return chunks

    def _index(self) -> None:
        self._docs = [Counter(_tokens(c.title + " " + c.text)) for c in self.chunks]
        self._len = [sum(d.values()) for d in self._docs]
        self._avg = sum(self._len) / max(len(self._len), 1)
        df: Counter = Counter()
        for d in self._docs:
            df.update(d.keys())
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    # ------------------------------------------------------------ searching
    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = _tokens(query)
        k1, b = 1.5, 0.75
        scored = []
        for i, doc in enumerate(self._docs):
            score = 0.0
            for t in q:
                f = doc.get(t, 0)
                if f:
                    norm = f + k1 * (1 - b + b * self._len[i] / self._avg)
                    score += self._idf.get(t, 0) * f * (k1 + 1) / norm
            if score > 0:
                scored.append((self.chunks[i], score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    # ------------------------------------------------------- exact lookups
    def get_product(self, product_id: str) -> Optional[dict]:
        return self.products.get(product_id.upper())
