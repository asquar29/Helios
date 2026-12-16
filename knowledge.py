"""Knowledge base and retrieval.

The agent never answers product questions from memory. It searches here, and
what it finds is what it is allowed to say. That is our main defence against
hallucination.

Retrieval is hybrid: BM25 (exact keywords) fused with character n-gram TF-IDF
(tolerant of typos and Hinglish spellings) by reciprocal-rank fusion. Step 7's
benchmark chose this: BM25 alone returned NOTHING for "warrenty on panals" or
"barish mein chalega kya", which forced the agent to say "let me check" on easy
questions. Hybrid raised hit@3 on the 40-question set; dense embeddings are the next
candidate (see docs/evaluation). All of it runs offline in well under a millisecond.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from logger import get_logger

log = get_logger("knowledge")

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
    def __init__(self, products_path=None, knowledge_path=None):
        if products_path is None or knowledge_path is None:
            from runtime import catalog_paths                 # edited copies (live app) win over the defaults
            p, k = catalog_paths()
            products_path, knowledge_path = products_path or p, knowledge_path or k
        with open(products_path, encoding="utf-8") as f:
            self.catalog = json.load(f)
        with open(knowledge_path, encoding="utf-8") as f:
            extra = json.load(f)

        self.products: dict[str, dict] = {p["id"]: p for p in self.catalog["products"]}
        self.policies: dict = self.catalog.get("policies", {})
        self.chunks: list[Chunk] = self._build_chunks(extra["entries"])
        self._index()
        log.info("knowledge base loaded: %d products, %d chunks (%s)", len(self.products), len(self.chunks),
                 products_path)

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
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._char_m = self._char_vec.fit_transform([f"{c.title} {c.title} {c.text}" for c in self.chunks])
        self._bm25_index()

    def _bm25_index(self) -> None:
        self._docs = [Counter(_tokens(c.title + " " + c.text)) for c in self.chunks]
        self._len = [sum(d.values()) for d in self._docs]
        self._avg = sum(self._len) / max(len(self._len), 1)
        df: Counter = Counter()
        for d in self._docs:
            df.update(d.keys())
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    # ------------------------------------------------------------ searching
    # Below this a fuzzy match is noise. Measured on the eval set: real typo matches score from ~0.19,
    # gibberish ~0.08-0.12. Off-topic but well-formed questions can still pass; the model then judges relevance.
    CHAR_MIN_SIMILARITY = 0.15

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        """Hybrid search: fuse the BM25 and character n-gram rankings (reciprocal-rank fusion)."""
        fused: dict[int, float] = {}
        for rank, (i, _) in enumerate(self._bm25_ranked(query)[:10]):
            fused[i] = fused.get(i, 0.0) + 1 / (60 + rank)
        for rank, (i, _) in enumerate(self._char_ranked(query)[:10]):
            fused[i] = fused.get(i, 0.0) + 1 / (60 + rank)
        best = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]
        if not best:
            log.info("knowledge search found nothing (query length %d)", len(query))
        return [(self.chunks[i], round(s, 5)) for i, s in best]

    def bm25_search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        return [(self.chunks[i], s) for i, s in self._bm25_ranked(query)[:k]]

    def _char_ranked(self, query: str) -> list[tuple[int, float]]:
        sims = (self._char_m @ self._char_vec.transform([query]).T).toarray().ravel()
        return [(int(i), float(sims[i])) for i in sims.argsort()[::-1] if sims[i] >= self.CHAR_MIN_SIMILARITY]

    def _bm25_ranked(self, query: str) -> list[tuple[int, float]]:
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
                scored.append((i, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    # ------------------------------------------------------- exact lookups
    def get_product(self, product_id: str) -> Optional[dict]:
        return self.products.get(product_id.upper())
