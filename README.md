# A chat agent with temporal graph memory

A terminal chat agent stores facts in a temporal knowledge graph and
retrieves them using both text matches and graph links. The demo runs
offline with the Python standard library.

## What it does and why

Plain RAG treats conversation history as isolated chunks — fast, but it has no
idea how facts relate or which ones are stale. Graph-based RAG understands
relationships but full graph traversals are too slow for real-time chat. The
production answer (e.g. [Zep's Graphiti](https://github.com/getzep/graphiti),
Apache-2.0) combines a **temporally-aware knowledge graph** with fast hybrid
retrieval. This repo implements that pattern's core, minus the heavy machinery:

- **Episodes → facts.** Every user message is stored verbatim (episodic memory)
  and mined for `(subject, predicate, object)` triples (semantic memory).
- **Time-aware edges.** Facts carry `valid_from` / `invalid_at` stamps. Saying
  "I moved to Berlin" doesn't delete "lives in Austin" — it *supersedes* it, so
  the agent answers "you live in Berlin (before that: Austin)".
- **Hybrid retrieval, no full-graph search.** A small BM25 index over raw
  episodes plus a one-hop expansion around entities named in the query — the
  same avoid-the-traversal instinct that makes production systems real-time.
- **Deterministic by design.** Extraction is regex-based and responses are
  template-based, so the demo runs with no model, no API key, no database. The
  seams are obvious: swap the extractor and responder for LLM calls (e.g. set a
  placeholder like `OPENAI_API_KEY` in your env for whichever provider you wire
  in) and keep the graph/retrieval layers unchanged.

The full-fat version of this idea — a real-time voice/video avatar whose memory
is Graphiti — lives in the open-source
[ai-engineering-hub avatar demo](https://github.com/patchy631/ai-engineering-hub/tree/main/ai-avatar-demo);
this repo is the readable core of the memory layer.

## Code map

| File | Responsibility |
|---|---|
| `graph.py` | `TemporalKnowledgeGraph`: edges with validity intervals, functional-predicate supersession, `about`/`history`/`current` queries |
| `extract.py` | Regex fact extractor (LLM stand-in) producing triples; `render` turns edges back into readable phrases |
| `retrieve.py` | From-scratch BM25 over episodes + `hybrid_retrieve` (lexical hits merged with one-hop graph expansion) |
| `agent.py` | `MemoryAgent`: write path (observe → index + graph update) and read path (question matchers, history-aware answers, retrieval fallback) |
| `demo.py` | Scripted conversation showing learning, supersession ("I moved to Berlin"), and history answers; dumps the final graph |
| `main.py` | Interactive REPL (`/graph` to inspect memory, `/quit` to exit) |
| `requirements.txt` | empty — stdlib only |
| `.gitignore` | caches and artifacts |

## Architecture

![A chat agent with temporal graph memory workflow from User message to Answer](docs/architecture.svg)

## Run it

```bash
python demo.py   # scripted walkthrough incl. the Austin -> Berlin supersession
python main.py   # interactive chat
```

No dependencies. In the demo, watch the `[memory]` lines as facts are learned
and updated, then the final dump showing current vs. superseded edges.
