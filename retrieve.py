"""Hybrid retrieval: lexical search over raw episodes + graph expansion.

This mirrors the retrieval design of fast graph-memory systems: instead of a
full graph traversal, combine (1) a cheap keyword index (BM25) over the raw
conversation episodes with (2) a one-hop expansion around the entities
mentioned in the query. Fast, and it surfaces both verbatim context and
structured facts.
"""

import math
import re
from collections import Counter


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids = []
        self.doc_tokens = []
        self.doc_freqs = []
        self.df = Counter()

    def add(self, doc_id, text):
        tokens = tokenize(text)
        self.doc_ids.append(doc_id)
        self.doc_tokens.append(tokens)
        freqs = Counter(tokens)
        self.doc_freqs.append(freqs)
        for term in freqs:
            self.df[term] += 1

    @property
    def avgdl(self):
        if not self.doc_tokens:
            return 0.0
        return sum(len(t) for t in self.doc_tokens) / len(self.doc_tokens)

    def search(self, query, top_k=3):
        n = len(self.doc_ids)
        if n == 0:
            return []
        avgdl = self.avgdl or 1.0
        scores = []
        q_terms = tokenize(query)
        for i in range(n):
            freqs = self.doc_freqs[i]
            dl = len(self.doc_tokens[i])
            score = 0.0
            for term in q_terms:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                df = self.df[term]
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                score += idf * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * dl / avgdl)
                )
            if score > 0:
                scores.append((score, self.doc_ids[i]))
        scores.sort(reverse=True)
        return [doc_id for _, doc_id in scores[:top_k]]


def hybrid_retrieve(query, graph, index, episodes, top_k=3):
    """Return (facts, episode_texts) relevant to the query.

    Facts come from a one-hop graph expansion around entities named in the
    query; episodes come from BM25 over the raw conversation history.
    """
    q_tokens = set(tokenize(query))
    facts = []
    seen = set()
    for entity in graph.entities():
        if q_tokens & set(tokenize(entity)):
            for edge in graph.about(entity):
                if edge.id not in seen:
                    seen.add(edge.id)
                    facts.append(edge)

    hits = index.search(query, top_k=top_k)
    return facts, [episodes[i] for i in hits]
