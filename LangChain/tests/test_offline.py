"""Offline checks (no API calls): schema validation, calculator tool, prompts, workflow wiring."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import ValidationError
from src.schemas import AnswerResponse, UserIntent
from src.tools import ToolLogger, create_calculator_tool
from src.prompts import get_chat_prompt_template, get_intent_classification_prompt
from src.agent import create_workflow

def raises(fn):
    try: fn()
    except ValidationError: return True
    return False

# schemas
a = AnswerResponse(question="q", answer="a", sources=["FIN-001"], confidence=0.8)
assert a.timestamp
assert raises(lambda: AnswerResponse(question="q", answer="a", sources=[], confidence=1.5))
assert raises(lambda: AnswerResponse(question="q", answer="a", sources=[], confidence=-0.1))
assert raises(lambda: AnswerResponse(question="q", answer="a", sources="FIN-001", confidence=0.5))
assert UserIntent(intent_type="qa", confidence=0.9, reasoning="r")
assert raises(lambda: UserIntent(intent_type="banana", confidence=0.9, reasoning="r"))
assert raises(lambda: UserIntent(intent_type="qa", confidence=2, reasoning="r"))
print("schemas OK")

# calculator
calc = create_calculator_tool(ToolLogger(tempfile.mkdtemp(), "t"))
cases = {"2+3": "5", "10/4": "2.5", "(12500000-11000000)/11000000*100": "13.6363636364",
         "2**10": "1024", "5/0": "Error: division by zero"}
for e, want in cases.items():
    got = calc.invoke({"expression": e}); assert got == want, (e, got, want)
for bad in ["__import__('os').system('dir')", "open('x')", "1; 2", "abs(-1)", ""]:
    assert calc.invoke({"expression": bad}).startswith("Error"), bad
assert isinstance(calc.invoke({"expression": "2+3"}), str)
print("calculator OK")

# prompts
for t in ("qa", "summarization", "calculation"):
    msgs = get_chat_prompt_template(t).invoke({"conversation_summary": "s", "active_documents": "d", "chat_history": []}).to_messages()
    print(" ", t, "->", msgs[0].content[:50].replace("\n", " "))
assert "calculator tool" in get_chat_prompt_template("calculation").invoke({"conversation_summary":"","active_documents":"","chat_history":[]}).to_messages()[0].content
get_intent_classification_prompt().format(user_input="x", conversation_history="y")
print("prompts OK")

# workflow
g = create_workflow().get_graph()
print("nodes:", sorted(g.nodes)); assert {"classify_intent","qa_agent","summarization_agent","calculation_agent","update_memory"} <= set(g.nodes)
print("workflow OK")
