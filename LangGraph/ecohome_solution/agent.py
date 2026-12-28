"""EcoHome Energy Advisor: a LangGraph tool-calling agent."""
import os
from datetime import datetime
from typing import Annotated, Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from models.energy import TODAY
from tools import ROOT, get_all_tools

load_dotenv(ROOT / ".env")


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    context: Dict[str, Any]          # user/home context (location, devices, preferences ...)
    steps: int                       # LLM calls this run (loop guard)


class Agent:
    """Contract: Agent(instructions, model=...) and invoke(question, context=None)."""

    def __init__(self, instructions: str, model: str = "gpt-4.1-mini", tools: Optional[List] = None,
                 temperature: float = 0.0, max_steps: int = 10):
        self.instructions = instructions
        self.tools = tools or get_all_tools()
        self.max_steps = max_steps
        self.llm = ChatOpenAI(model=model, temperature=temperature,
                              api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"))
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        self.graph = self._build_graph()

    # ---- nodes
    def _system_message(self, context: Dict[str, Any]) -> SystemMessage:
        ctx_lines = [f"- {k}: {v}" for k, v in (context or {}).items()]
        text = (f"{self.instructions}\n\n## Current context\n- Today's date: {TODAY.isoformat()} "
                f"({TODAY.strftime('%A')})\n" + "\n".join(ctx_lines))
        return SystemMessage(content=text)

    def _call_model(self, state: AgentState) -> Dict[str, Any]:
        msgs = [self._system_message(state.get("context", {}))] + state["messages"]
        try:
            reply = self.llm_with_tools.invoke(msgs)
        except Exception as e:  # noqa: BLE001  - never crash the graph on an API error
            reply = AIMessage(content=f"Sorry, I could not complete the analysis right now ({type(e).__name__}). "
                                      "Please try again.")
        return {"messages": [reply], "steps": state.get("steps", 0) + 1}

    def _route(self, state: AgentState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None) and state.get("steps", 0) < self.max_steps:
            return "tools"
        return END

    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("agent", self._call_model)
        g.add_node("tools", ToolNode(self.tools, handle_tool_errors=True))   # tool exceptions -> messages
        g.set_entry_point("agent")
        g.add_conditional_edges("agent", self._route, {"tools": "tools", END: END})
        g.add_edge("tools", "agent")
        return g.compile(checkpointer=InMemorySaver())

    # ---- public API
    def invoke(self, question: str, context: Optional[Dict[str, Any]] = None,
               thread_id: Optional[str] = None) -> Dict[str, Any]:
        """Run the agent. Returns the final graph state; state['messages'] holds the full trace."""
        config = {"configurable": {"thread_id": thread_id or f"t-{datetime.now().timestamp()}"},
                  "recursion_limit": 40}
        return self.graph.invoke({"messages": [HumanMessage(content=question)],
                                  "context": context or {}, "steps": 0}, config=config)

    def get_final_answer(self, state: Dict[str, Any]) -> str:
        return state["messages"][-1].content
