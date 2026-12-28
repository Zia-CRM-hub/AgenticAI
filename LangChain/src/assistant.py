"""Main assistant: owns the LLM, tools, workflow and session persistence."""
import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from src.agent import create_workflow
from src.retrieval import DocumentRetriever
from src.tools import ToolLogger, get_all_tools

ROOT = Path(__file__).resolve().parent.parent


class DocumentAssistant:
    def __init__(self, model: str = "gpt-4.1-mini", user_id: str = "user", llm=None):
        load_dotenv(ROOT / ".env")
        self.llm = llm or ChatOpenAI(model=model, temperature=0,
                                     api_key=os.getenv("OPENAI_API_KEY"),
                                     base_url=os.getenv("OPENAI_BASE_URL"))
        self.retriever = DocumentRetriever()
        self.workflow = create_workflow()
        self.user_id = user_id
        self.sessions_dir = ROOT / "sessions"
        self.logs_dir = ROOT / "logs"
        self.sessions_dir.mkdir(exist_ok=True)
        self.session_id: Optional[str] = None
        self.turns: list = []
        self.loggers: Dict[str, ToolLogger] = {}
        self._actions_seen: Dict[str, int] = {}   # actions_taken accumulates per thread; slice per turn

    def start_session(self, session_id: Optional[str] = None) -> str:
        self.session_id = session_id or datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        path = self.sessions_dir / f"{self.session_id}.json"
        self.turns = json.loads(path.read_text())["turns"] if path.exists() else []
        return self.session_id

    def process_message(self, user_input: str) -> Dict[str, Any]:
        if not self.session_id:
            self.start_session()
        logger = self.loggers.setdefault(
            self.session_id, ToolLogger(str(self.logs_dir), self.session_id))
        tools = get_all_tools(self.retriever, logger)
        config = {"configurable": {"thread_id": self.session_id, "llm": self.llm, "tools": tools,
                                      "valid_doc_ids": [d["id"] for d in self.retriever.list_documents()]}}
        state = self.workflow.invoke(
            {"user_input": user_input, "messages": [HumanMessage(content=user_input)],
             "session_id": self.session_id, "user_id": self.user_id,
             "actions_taken": [], "tools_used": []},
            config=config)
        seen = self._actions_seen.get(self.session_id, 0)
        self._actions_seen[self.session_id] = len(state["actions_taken"])
        turn = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "user_input": user_input,
            "intent": state["intent"].model_dump(),
            "actions_taken": state["actions_taken"][seen:],
            "tools_used": state.get("tools_used", []),
            "response": state["current_response"],
            "reply": state["messages"][-1].content,
            "conversation_summary": state.get("conversation_summary"),
            "active_documents": state.get("active_documents"),
        }
        self.turns.append(turn)
        self._save_session()
        return turn

    def _save_session(self):
        (self.sessions_dir / f"{self.session_id}.json").write_text(json.dumps(
            {"session_id": self.session_id, "user_id": self.user_id, "turns": self.turns},
            indent=2, default=str))
