"""End-to-end wiring test of the LangGraph workflow with a SCRIPTED stand-in LLM (no API calls).
Verifies routing, tool loop, structured outputs, memory (checkpointer), session + log files.
It does NOT evaluate real model quality - run `python main.py --demo` with a live key for that."""
import json, re, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage
from src.assistant import DocumentAssistant
from src.schemas import *


class _Runner:
    def __init__(self, fn): self.fn = fn
    def invoke(self, x, *a, **k): return self.fn(x)


class ScriptedLLM:
    seen_histories = []

    def with_structured_output(self, schema):
        def run(x):
            text = x if isinstance(x, str) else " ".join(str(m.content) for m in x)
            if schema is UserIntent:
                m = re.search(r"User input: (.*)", text).group(1).lower()
                self.seen_histories.append(text.split("Conversation history:")[1].split("User input:")[0].strip())
                t = ("calculation" if re.search(r"calculate|growth|total due", m) else
                     "summarization" if re.search(r"summar|key points", m) else
                     "qa" if re.search(r"what|how|who", m) else "unknown")
                return UserIntent(intent_type=t, confidence=0.95, reasoning="keyword rule")
            if schema is UpdateMemoryResponse:
                return UpdateMemoryResponse(summary="Discussed docs.", document_ids=re.findall(r"[A-Z]{3}-\d{3}", text)[:2])
            if schema is AnswerResponse:
                return AnswerResponse(question="q", answer="Net income was $1,900,000.", sources=["FIN-001"], confidence=0.97)
            if schema is SummarizationResponse:
                return SummarizationResponse(original_length=400, summary="Summary.", key_points=["a", "b"], document_ids=["HLT-002"])
            if schema is CalculationResponse:
                res = [m.content for m in x if m.type == "tool" and m.name != "document_reader"][-1]
                return CalculationResponse(expression="(12500000-11000000)/11000000*100", result=res,
                                           explanation="Growth.", sources=["FIN-001"])
        return _Runner(run)

    def bind_tools(self, tools):
        def run(msgs):
            n_tool = sum(m.type == "tool" for m in msgs)
            sysmsg = msgs[0].content
            if n_tool == 0:
                return AIMessage(content="", tool_calls=[{"name": "document_reader", "args": {"doc_id": "FIN-001"}, "id": "c1"}])
            if n_tool == 1 and "calculation assistant" in sysmsg:
                return AIMessage(content="", tool_calls=[{"name": "calculator", "args": {"expression": "(12500000-11000000)/11000000*100"}, "id": "c2"}])
            return AIMessage(content="done")
        return _Runner(run)


for d in ("sessions", "logs"):
    for f in (ROOT / d).glob("mock-*.json"): f.unlink()

a = DocumentAssistant(llm=ScriptedLLM())
a.start_session("mock-test")
turns = [a.process_message(q) for q in [
    "What was Acme's net income?", "Summarize the lab results", "Calculate revenue growth Q2 to Q3", "hello there"]]
paths = [t["actions_taken"] for t in turns]
for q, t in zip(range(4), turns):
    print(t["intent"]["intent_type"], t["actions_taken"], t["tools_used"])
assert paths[0] == ["classify_intent", "qa_agent", "update_memory"]
assert paths[1] == ["classify_intent", "summarization_agent", "update_memory"]
assert paths[2] == ["classify_intent", "calculation_agent", "update_memory"]
assert paths[3] == ["classify_intent", "qa_agent", "update_memory"]            # unknown -> qa default
assert "calculator" in turns[2]["tools_used"] and turns[2]["response"]["result"] == "13.6363636364"
assert "Acme" in ScriptedLLM.seen_histories[-1] or "Assistant:" in ScriptedLLM.seen_histories[-1]  # memory reaches classifier
log = json.loads((ROOT / "logs" / "mock-test.json").read_text())
assert any(e["tool"] == "calculator" for e in log) and any(e["tool"] == "document_reader" for e in log)
sess = json.loads((ROOT / "sessions" / "mock-test.json").read_text()); assert len(sess["turns"]) == 4
print("mock workflow test OK:", len(log), "tool-log entries,", len(sess["turns"]), "saved turns")
