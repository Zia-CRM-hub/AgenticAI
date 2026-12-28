"""LangChain tools: calculator + document tools, with per-session usage logging."""
import json
import re
from datetime import datetime
from pathlib import Path
from typing import List

from langchain_core.tools import tool

from src.retrieval import DocumentRetriever

SAFE_EXPRESSION = re.compile(r"^[0-9+\-*/().%\s]+$")


class ToolLogger:
    """Appends every tool call to logs/<session_id>.json (auto-created)."""

    def __init__(self, logs_dir: str = "logs", session_id: str = "default"):
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.path = self.logs_dir / f"{session_id}.json"
        self.entries = json.loads(self.path.read_text()) if self.path.exists() else []

    def log_tool_use(self, tool_name: str, input_data: dict, output: str):
        self.entries.append({"timestamp": datetime.now().isoformat(timespec="seconds"),
                             "tool": tool_name, "input": input_data, "output": output})
        self.path.write_text(json.dumps(self.entries, indent=2))


def create_calculator_tool(logger: ToolLogger):
    @tool
    def calculator(expression: str) -> str:
        """Evaluate a mathematical expression and return the result as a string.

        Use this for ALL arithmetic, however simple. Supports + - * / % ** parentheses
        and decimals, e.g. "(12500000 - 11000000) / 11000000 * 100". Numbers must be
        plain digits (no $ signs or commas).
        """
        try:
            expr = expression.strip()
            if not expr or not SAFE_EXPRESSION.match(expr):
                raise ValueError("only digits and + - * / ( ) . % ** are allowed")
            value = eval(expr, {"__builtins__": {}}, {})  # restricted by the whitelist above
            if isinstance(value, float):
                value = round(value, 10)
                if value == int(value):
                    value = int(value)
            result = str(value)
        except ZeroDivisionError:
            result = "Error: division by zero"
        except Exception as e:  # noqa: BLE001
            result = f"Error: invalid expression ({e})"
        logger.log_tool_use("calculator", {"expression": expression}, result)
        return result

    return calculator


def create_document_tools(retriever: DocumentRetriever, logger: ToolLogger):
    @tool
    def document_searcher(query: str) -> str:
        """Search the document library by keywords. Returns matching document IDs, titles and a snippet."""
        hits = retriever.search(query)
        out = "\n".join(f"{d['id']} | {d['type']} | {d['title']} | {d['content'][:120]}..." for d in hits) \
            or "No matching documents found."
        logger.log_tool_use("document_searcher", {"query": query}, out)
        return out

    @tool
    def document_reader(doc_id: str) -> str:
        """Read the full text of one document by its ID (e.g. FIN-001, HLT-002)."""
        d = retriever.get_document_by_id(doc_id)
        out = (f"[{d['id']}] {d['title']}\n{d['content']}" if d
               else f"Document '{doc_id}' not found. Available: "
                    + ", ".join(x["id"] for x in retriever.list_documents()))
        logger.log_tool_use("document_reader", {"doc_id": doc_id}, out)
        return out

    @tool
    def document_lister() -> str:
        """List every available document with its ID, type and title."""
        out = "\n".join(f"{d['id']} | {d['type']} | {d['title']}" for d in retriever.list_documents())
        logger.log_tool_use("document_lister", {}, out)
        return out

    return [document_searcher, document_reader, document_lister]


def get_all_tools(retriever: DocumentRetriever, logger: ToolLogger) -> List:
    return [create_calculator_tool(logger)] + create_document_tools(retriever, logger)
