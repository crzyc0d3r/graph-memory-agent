"""Rule-based fact extraction from first-person chat messages.

Production memory systems use an LLM for this step; a handful of regex
patterns keeps this demo deterministic and dependency-free while exercising
the same downstream graph machinery. Each pattern yields
(subject, predicate, object) triples with the speaker as "user".
"""

import re

END = r"(?:[.,!?;]|$| and\b| but\b)"

PATTERNS = [
    (re.compile(r"\bmy name is (\w+)", re.I), "is_named", 1),
    (re.compile(r"\bi live in ([\w ]+?)" + END, re.I), "lives_in", 1),
    (re.compile(r"\bi(?: just| recently)? moved to ([\w ]+?)" + END, re.I), "lives_in", 1),
    (re.compile(r"\bi work (?:at|for) ([\w& ]+?)" + END, re.I), "works_at", 1),
    (re.compile(r"\bi(?:'m| am) an? ([\w ]*?(?:engineer|designer|scientist|developer|manager|teacher|writer))", re.I), "has_role", 1),
    (re.compile(r"\bi (?:really )?(?:like|love|enjoy) ([\w ]+?)" + END, re.I), "likes", 1),
]

FAVORITE = re.compile(r"\bmy favou?rite (\w+) is ([\w ]+?)" + END, re.I)
PET = re.compile(r"\bmy (dog|cat|bird|fish)(?:'s name is| is (?:called|named)) (\w+)", re.I)
RELATION = re.compile(r"\b(\w+) is my (friend|sister|brother|boss|wife|husband|partner|colleague)", re.I)


def extract(text):
    """Return a list of (subject, predicate, object) triples found in text."""
    triples = []
    for pattern, predicate, group in PATTERNS:
        for match in pattern.finditer(text):
            triples.append(("user", predicate, match.group(group)))

    for match in FAVORITE.finditer(text):
        category = match.group(1).lower()
        triples.append(("user", f"favorite_{category}", match.group(2)))

    for match in PET.finditer(text):
        species = match.group(1).lower()
        triples.append(("user", f"has_{species}", match.group(2)))

    for match in RELATION.finditer(text):
        name, relation = match.group(1), match.group(2).lower()
        triples.append(("user", f"has_{relation}", name))

    return triples


def render(predicate, obj, subject="user"):
    """Turn an edge back into a readable phrase."""
    who = "you" if subject == "user" else subject.title()
    if predicate == "is_named":
        return f"{who} are named {obj.title()}" if who == "you" else f"{who} is named {obj.title()}"
    if predicate == "lives_in":
        return f"{who} live in {obj.title()}" if who == "you" else f"{who} lives in {obj.title()}"
    if predicate == "works_at":
        return f"{who} work at {obj.title()}" if who == "you" else f"{who} works at {obj.title()}"
    if predicate == "has_role":
        return f"{who} are a {obj}" if who == "you" else f"{who} is a {obj}"
    if predicate == "likes":
        return f"{who} like {obj}" if who == "you" else f"{who} likes {obj}"
    if predicate.startswith("favorite_"):
        return f"your favorite {predicate[len('favorite_'):]} is {obj}"
    if predicate.startswith("has_") and predicate[4:] in {"dog", "cat", "bird", "fish"}:
        return f"{who} have a {predicate[4:]} named {obj.title()}"
    if predicate.startswith("has_"):
        return f"{obj.title()} is your {predicate[4:]}"
    return f"{who}: {predicate} {obj}"
