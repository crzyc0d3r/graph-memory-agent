"""A chat agent whose memory is a temporal knowledge graph.

Every user message becomes an *episode*: it is indexed for lexical search and
mined for facts that update the graph (superseding stale values rather than
deleting them). Questions are answered from current facts, with superseded
history available for "used to" answers. Responses are template-based so the
whole loop runs offline; swap in an LLM for generation and extraction to scale
the same architecture up.
"""

import re

from extract import extract, render
from graph import TemporalKnowledgeGraph
from retrieve import BM25, hybrid_retrieve

QUESTION_ANSWERERS = [
    (re.compile(r"where do i live", re.I), ("user", "lives_in")),
    (re.compile(r"where do i work", re.I), ("user", "works_at")),
    (re.compile(r"what(?:'s| is) my name", re.I), ("user", "is_named")),
    (re.compile(r"what do i do(?: for work| for a living)", re.I), ("user", "has_role")),
]

FAVORITE_Q = re.compile(r"what(?:'s| is) my favou?rite (\w+)", re.I)
ABOUT_Q = re.compile(r"what do you (?:know|remember) about ([\w ]+?)(?:\?|$)", re.I)


class MemoryAgent:
    def __init__(self):
        self.graph = TemporalKnowledgeGraph()
        self.index = BM25()
        self.episodes = []

    # ------------------------------------------------------------------
    # write path: every message updates episodic + graph memory
    # ------------------------------------------------------------------

    def observe(self, text):
        episode = len(self.episodes)
        self.episodes.append(text)
        self.index.add(episode, text)

        updates = []
        for subject, predicate, obj in extract(text):
            edge, superseded = self.graph.assert_fact(
                subject, predicate, obj, episode
            )
            for old in superseded:
                updates.append(
                    f"updated {predicate.replace('_', ' ')}: "
                    f"'{old.obj}' -> '{edge.obj}'"
                )
            if not superseded and edge.valid_from == episode:
                updates.append(f"learned: {render(predicate, edge.obj, subject)}")
        return updates

    # ------------------------------------------------------------------
    # read path: answer from current facts, with history for supersessions
    # ------------------------------------------------------------------

    def _answer_functional(self, subject, predicate):
        edge = self.graph.current(subject, predicate)
        if edge is None:
            return "I don't know that yet - tell me!"
        sentence = render(predicate, edge.obj, subject)
        answer = sentence[0].upper() + sentence[1:] + "."
        past = [e for e in self.graph.history(subject, predicate) if not e.current]
        if past:
            previous = ", ".join(e.obj.title() for e in past)
            answer += f" (Before that: {previous}.)"
        return answer

    def _answer_about(self, entity):
        edges = self.graph.about(entity)
        if not edges:
            return f"I don't have anything about {entity} in memory yet."
        lines = [render(e.predicate, e.obj, e.subject) for e in edges]
        return "Here's what I remember: " + "; ".join(lines) + "."

    def _answer_fallback(self, text):
        facts, episode_hits = hybrid_retrieve(
            text, self.graph, self.index, self.episodes
        )
        parts = []
        if facts:
            parts.append(
                "Related facts: "
                + "; ".join(render(e.predicate, e.obj, e.subject) for e in facts[:4])
                + "."
            )
        if episode_hits:
            parts.append(
                "You previously said: " + " | ".join(f'"{t}"' for t in episode_hits[:2])
            )
        if not parts:
            return "Noted. I don't have related memories yet."
        return " ".join(parts)

    def respond(self, text):
        updates = self.observe(text)

        answer = None
        if "?" in text or text.lower().startswith(("what", "where", "who", "do you")):
            for pattern, (subject, predicate) in QUESTION_ANSWERERS:
                if pattern.search(text):
                    answer = self._answer_functional(subject, predicate)
                    break
            if answer is None:
                match = FAVORITE_Q.search(text)
                if match:
                    answer = self._answer_functional(
                        "user", f"favorite_{match.group(1).lower()}"
                    )
            if answer is None:
                match = ABOUT_Q.search(text)
                if match:
                    answer = self._answer_about(match.group(1))
            if answer is None:
                answer = self._answer_fallback(text)
        elif updates:
            answer = "Got it. " + "; ".join(updates) + "."
        else:
            answer = self._answer_fallback(text)

        return answer, updates
