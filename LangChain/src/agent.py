"""LangGraph workflow: classify_intent -> (qa | summarization | calculation) -> update_memory -> END."""
import operator
from typing import Annotated, Any, Dict, List, Optional, Type

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from src.prompts import (get_chat_prompt_template, get_intent_classification_prompt,
                         get_memory_summary_prompt)
from src.schemas import (AnswerResponse, CalculationResponse, SummarizationResponse,
                         UpdateMemoryResponse, UserIntent)

MAX_TOOL_ROUNDS = 8


class AgentState(TypedDict):
    user_input: Optional[str]
    messages: Annotated[List[BaseMessage], add_messages]
    intent: Optional[UserIntent]
    next_step: Optional[str]
    conversation_summary: Optional[str]
    active_documents: Optional[List[str]]
    current_response: Optional[Dict[str, Any]]
    tools_used: List[str]
    session_id: Optional[str]
    user_id: Optional[str]
    actions_taken: Annotated[List[str], operator.add]   # reducer: accumulates node names


def _history_text(messages: List[BaseMessage], limit: int = 6, skip_last: bool = False) -> str:
    msgs = messages[:-1] if skip_last else messages
    lines = [f"{'User' if m.type == 'human' else 'Assistant'}: {m.content}" for m in msgs[-limit:]
             if m.type in ("human", "ai") and m.content]
    return "\n".join(lines) or "(no previous messages)"


def classify_intent(state: AgentState, config: RunnableConfig) -> AgentState:
    """Node 1: ask the LLM (structured output = UserIntent) and choose the next node."""
    llm = config.get("configurable", {}).get("llm")
    structured_llm = llm.with_structured_output(UserIntent)
    prompt = get_intent_classification_prompt().format(
        user_input=state["user_input"],
        conversation_history=_history_text(state.get("messages", []), skip_last=True))
    intent = structured_llm.invoke(prompt)
    routes = {"qa": "qa_agent", "summarization": "summarization_agent",
              "calculation": "calculation_agent"}
    return {"actions_taken": ["classify_intent"], "intent": intent,
            "next_step": routes.get(intent.intent_type, "qa_agent")}


def _run_agent(state: AgentState, config: RunnableConfig, intent_type: str,
               schema: Type, node_name: str) -> AgentState:
    """Shared tool-calling loop followed by a structured-output final call."""
    cfg = config.get("configurable", {})
    llm, tools = cfg.get("llm"), cfg.get("tools", [])
    tool_map = {t.name: t for t in tools}

    template = get_chat_prompt_template(intent_type)
    msgs = template.invoke({
        "conversation_summary": state.get("conversation_summary") or "(none yet)",
        "active_documents": ", ".join(state.get("active_documents") or []) or "(none yet)",
        "chat_history": state["messages"],
    }).to_messages()

    llm_with_tools = llm.bind_tools(tools)
    used: List[str] = []
    nudges = 0
    for _ in range(MAX_TOOL_ROUNDS):
        ai = llm_with_tools.invoke(msgs)
        msgs.append(ai)
        if not ai.tool_calls:
            # Grounding guard: never answer from memory - documents must be read this turn.
            if "document_reader" not in used and nudges < 2:
                nudges += 1
                msgs.append(HumanMessage(content=(
                    "You have not read any document this turn. Use document_searcher (try different "
                    "keywords, or document_lister) and then document_reader to read the relevant "
                    "document(s) before answering. Do not answer from memory.")))
                continue
            break
        for call in ai.tool_calls:
            used.append(call["name"])
            try:
                out = tool_map[call["name"]].invoke(call["args"])
            except Exception as e:  # noqa: BLE001
                out = f"Tool error: {e}"
            msgs.append(ToolMessage(content=str(out), tool_call_id=call["id"]))

    msgs.append(HumanMessage(content="Now give your final structured response based on the tool results above."
                                     f" The original request was: {state['user_input']}"))
    result = llm.with_structured_output(schema).invoke(msgs)

    from datetime import datetime
    if hasattr(result, "timestamp"):
        result.timestamp = datetime.now()
    valid = set(cfg.get("valid_doc_ids", []))
    keep = (lambda ids: [i for i in ids if i in valid] if valid else list(ids))
    if schema is AnswerResponse:
        text, docs = result.answer, result.sources
    elif schema is SummarizationResponse:
        text = result.summary + "\n\nKey points:\n" + "\n".join(f"- {p}" for p in result.key_points)
        docs = result.document_ids
    else:
        text = (f"{result.explanation}\n\nExpression: {result.expression}\nResult: {result.result}")
        docs = result.sources

    docs = keep(docs)
    if hasattr(result, "sources"):
        result.sources = docs
    if hasattr(result, "document_ids"):
        result.document_ids = docs
    return {"messages": [AIMessage(content=text)],
            "actions_taken": [node_name],
            "current_response": result.model_dump(mode="json"),
            "tools_used": used,
            "active_documents": docs or state.get("active_documents") or [],
            "next_step": "update_memory"}


def qa_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    return _run_agent(state, config, "qa", AnswerResponse, "qa_agent")


def summarization_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    return _run_agent(state, config, "summarization", SummarizationResponse, "summarization_agent")


def calculation_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    return _run_agent(state, config, "calculation", CalculationResponse, "calculation_agent")


def update_memory(state: AgentState, config: RunnableConfig) -> AgentState:
    """Final node: refresh the conversation summary and the list of active documents."""
    llm = config.get("configurable", {}).get("llm")
    structured_llm = llm.with_structured_output(UpdateMemoryResponse)
    prompt = get_memory_summary_prompt().format(
        previous_summary=state.get("conversation_summary") or "(none)",
        recent_messages=_history_text(state["messages"], limit=6))
    result = structured_llm.invoke(prompt)
    valid = set(config.get("configurable", {}).get("valid_doc_ids", []))
    ids = [i for i in result.document_ids if i in valid] if valid else result.document_ids
    return {"actions_taken": ["update_memory"],
            "conversation_summary": result.summary,
            "active_documents": ids or state.get("active_documents") or [],
            "next_step": "end"}


def route_by_intent(state: AgentState) -> str:
    return state.get("next_step") or "qa_agent"


def create_workflow():
    """Build and compile the graph (with an InMemorySaver checkpointer)."""
    workflow = StateGraph(AgentState)
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("qa_agent", qa_agent)
    workflow.add_node("summarization_agent", summarization_agent)
    workflow.add_node("calculation_agent", calculation_agent)
    workflow.add_node("update_memory", update_memory)

    workflow.set_entry_point("classify_intent")
    workflow.add_conditional_edges("classify_intent", route_by_intent, {
        "qa_agent": "qa_agent",
        "summarization_agent": "summarization_agent",
        "calculation_agent": "calculation_agent",
    })
    for node in ("qa_agent", "summarization_agent", "calculation_agent"):
        workflow.add_edge(node, "update_memory")
    workflow.add_edge("update_memory", END)
    return workflow.compile(checkpointer=InMemorySaver(
        serde=JsonPlusSerializer(allowed_msgpack_modules=[("src.schemas", "UserIntent")])))
