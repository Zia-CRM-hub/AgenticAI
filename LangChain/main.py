"""Entry point.  python main.py          -> interactive chat
                 python main.py --demo   -> scripted multi-turn demo (all three intents)"""
import sys

from src.assistant import DocumentAssistant

DEMO = [
    "What was Acme Corp's net income in Q3 2024?",
    "And how much cash did they have?",                       # follow-up (memory)
    "Summarize the laboratory results for Maria Lopez.",
    "What is the revenue growth percentage from Q2 to Q3 2024 for Acme?",
    "Calculate the total due on invoice INV-2024-0457 including tax.",
    "What was Maria Lopez's patient copay on her insurance claim?",
    "Give me the key points of the Acme earnings report.",
    "Hello, what's the weather like today?",                  # unknown -> default qa
]


def show(turn):
    r = turn["intent"]
    print(f"  [intent={r['intent_type']} conf={r['confidence']:.2f}] path={' -> '.join(turn['actions_taken'])}")
    print(f"  tools: {turn['tools_used']}")
    print(f"  Assistant: {turn['reply']}")
    print(f"  memory: {turn['conversation_summary']} | docs={turn['active_documents']}\n")


def main():
    a = DocumentAssistant()
    sid = a.start_session("demo-session" if "--demo" in sys.argv else None)
    print(f"Session: {sid}\n")
    if "--demo" in sys.argv:
        for q in DEMO:
            print(f"You: {q}")
            show(a.process_message(q))
        return
    print("Document assistant ready. Type 'quit' to exit.")
    while True:
        q = input("You: ").strip()
        if q.lower() in ("quit", "exit", ""):
            break
        show(a.process_message(q))


if __name__ == "__main__":
    main()
