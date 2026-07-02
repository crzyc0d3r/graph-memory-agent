"""Interactive REPL: chat with the graph-memory agent in your terminal."""

from agent import MemoryAgent


def main():
    agent = MemoryAgent()
    print("Chat with the memory agent. Try: 'my name is ...', 'i live in ...',")
    print("'i moved to ...', 'where do i live?', 'what do you know about ...?'")
    print("Type /graph to dump memory, /quit to exit.\n")

    while True:
        try:
            text = input("you  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in {"/quit", "/exit"}:
            break
        if text.lower() == "/graph":
            for edge in agent.graph.current_edges():
                print(f"  ({edge.subject}) -[{edge.predicate}]-> ({edge.obj})")
            continue
        answer, updates = agent.respond(text)
        for update in updates:
            print(f"  [memory] {update}")
        print(f"agent> {answer}")


if __name__ == "__main__":
    main()
