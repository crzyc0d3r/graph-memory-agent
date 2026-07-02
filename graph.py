"""A temporal knowledge graph: facts as edges with validity intervals.

The key idea borrowed from production memory layers: memory is not a bag of
chunks but a graph of (subject, predicate, object) edges, each stamped with
when it became valid and when it stopped being valid. New information does not
delete old facts - it *invalidates* them, so the agent can answer both "where
does the user live?" and "where did the user use to live?".
"""

import itertools
from dataclasses import dataclass
from typing import Optional

# Predicates that can hold only one current value per subject. Asserting a new
# value supersedes (invalidates) the old edge instead of coexisting with it.
FUNCTIONAL_PREDICATES = {"is_named", "lives_in", "works_at", "has_role"}


def is_functional(predicate):
    return predicate in FUNCTIONAL_PREDICATES or predicate.startswith("favorite_")


@dataclass
class Edge:
    id: int
    subject: str
    predicate: str
    obj: str
    valid_from: int  # episode index when the fact was asserted
    invalid_at: Optional[int] = None  # episode index when it was superseded

    @property
    def current(self):
        return self.invalid_at is None


class TemporalKnowledgeGraph:
    def __init__(self):
        self.edges = []
        self._ids = itertools.count()

    def assert_fact(self, subject, predicate, obj, episode):
        """Add a fact; supersede any conflicting current fact.

        Returns (edge, superseded_edges). Re-asserting an identical current
        fact is a no-op that returns the existing edge.
        """
        subject, obj = subject.strip().lower(), obj.strip().lower()

        for edge in self.current_edges():
            if (edge.subject, edge.predicate, edge.obj) == (subject, predicate, obj):
                return edge, []

        superseded = []
        if is_functional(predicate):
            for edge in self.current_edges():
                if edge.subject == subject and edge.predicate == predicate:
                    edge.invalid_at = episode
                    superseded.append(edge)

        edge = Edge(next(self._ids), subject, predicate, obj, episode)
        self.edges.append(edge)
        return edge, superseded

    def current_edges(self):
        return [e for e in self.edges if e.current]

    def current(self, subject, predicate):
        """The single current value for a functional predicate, or None."""
        for edge in self.current_edges():
            if edge.subject == subject and edge.predicate == predicate:
                return edge
        return None

    def about(self, entity):
        """All current edges touching an entity (as subject or object)."""
        entity = entity.strip().lower()
        return [
            e for e in self.current_edges() if entity in (e.subject, e.obj)
        ]

    def history(self, subject, predicate):
        """Every edge ever asserted for subject+predicate, in order."""
        return [
            e
            for e in self.edges
            if e.subject == subject and e.predicate == predicate
        ]

    def entities(self):
        names = set()
        for e in self.current_edges():
            names.add(e.subject)
            names.add(e.obj)
        return names
