"""A scripted conversation that exercises the memory system end to end:
learning facts, superseding them over time, and answering with history."""

from agent import MemoryAgent

SCRIPT = [
    "Hi! My name is Alex.",
    "I live in Austin and I work at Hooli.",
    "My favorite coffee is a flat white. My dog is named Biscuit.",
    "I really like rock climbing.",
    "Quick update: I moved to Berlin!",
    "Where do I live?",
    "What is my favorite coffee?",
    "What do you know about biscuit?",
    "Tell me about climbing?",
]


def main():
    agent = MemoryAgent()
    for line in SCRIPT:
        print(f"\nuser > {line}")
        answer, updates = agent.respond(line)
        for update in updates:
            print(f"  [memory] {update}")
        print(f"agent> {answer}")

    print("\n--- current knowledge graph ---")
    for edge in agent.graph.current_edges():
        print(f"  ({edge.subject}) -[{edge.predicate}]-> ({edge.obj})  "
              f"since episode {edge.valid_from}")
    print("--- superseded (still queryable as history) ---")
    for edge in agent.graph.edges:
        if not edge.current:
            print(f"  ({edge.subject}) -[{edge.predicate}]-> ({edge.obj})  "
                  f"episodes {edge.valid_from}..{edge.invalid_at}")


if __name__ == "__main__":
    main()
