"""Reusable agent library for the InnovateNext agentic workflow.

Seven agents, each a small building block:

* DirectPromptAgent             - sends a prompt straight to the LLM (no persona, no context).
* AugmentedPromptAgent          - answers while adopting a persona.
* KnowledgeAugmentedPromptAgent - persona + answers ONLY from supplied knowledge.
* RAGKnowledgePromptAgent       - chunks and embeds a large text, retrieves the best chunk, answers from it.
* EvaluationAgent               - checks a worker agent's answer against criteria and iterates with corrections.
* RoutingAgent                  - sends a prompt to the best-matching agent using embedding similarity.
* ActionPlanningAgent           - turns a high-level goal into an ordered list of steps.

Configuration (environment / .env):
    OPENAI_BASE_URL   optional, e.g. https://openai.vocareum.com/v1 for Vocareum keys
    CHAT_MODEL        optional, default gpt-4.1-mini
    EMBEDDING_MODEL   optional, default text-embedding-3-large
"""
from __future__ import annotations

import os
import re
from typing import Callable, Dict, List, Optional

import numpy as np
from openai import OpenAI

CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4.1-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")


def _make_client(openai_api_key: str) -> OpenAI:
    """Create an OpenAI client; honours OPENAI_BASE_URL for proxy-style keys."""
    return OpenAI(api_key=openai_api_key, base_url=os.getenv("OPENAI_BASE_URL") or None)


def _chat(client: OpenAI, messages: List[Dict[str, str]], temperature: float = 0) -> str:
    resp = client.chat.completions.create(model=CHAT_MODEL, messages=messages, temperature=temperature)
    return (resp.choices[0].message.content or "").strip()


def _embed(client: OpenAI, text: str) -> np.ndarray:
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=text, encoding_format="float")
    return np.array(resp.data[0].embedding, dtype=float)


def _persona(persona: str) -> str:
    """Normalise a persona so it can follow "You are": accepts "a professor" or "You are a professor"."""
    return re.sub(r"^\s*you are\s+", "", persona.strip(), flags=re.IGNORECASE)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# --------------------------------------------------------------------------- 1. Direct


class DirectPromptAgent:
    """Sends the user's prompt to the LLM exactly as given: no system prompt, no persona."""

    def __init__(self, openai_api_key: str):
        self.openai_api_key = openai_api_key
        self.client = _make_client(openai_api_key)

    def respond(self, prompt: str) -> str:
        return _chat(self.client, [{"role": "user", "content": prompt}])


# ------------------------------------------------------------------------- 2. Augmented


class AugmentedPromptAgent:
    """Answers prompts while adopting a persona (e.g. "a college professor")."""

    def __init__(self, openai_api_key: str, persona: str):
        self.openai_api_key = openai_api_key
        self.persona = persona
        self.client = _make_client(openai_api_key)

    def respond(self, input_text: str) -> str:
        system = (
            f"You are {_persona(self.persona)}. "
            "Forget all previous context. Respond in the voice and style of this persona."
        )
        return _chat(self.client, [{"role": "system", "content": system},
                                   {"role": "user", "content": input_text}])


# ----------------------------------------------------------------- 3. Knowledge augmented


class KnowledgeAugmentedPromptAgent:
    """Persona + a fixed body of knowledge. Answers using ONLY that knowledge, not the model's own."""

    def __init__(self, openai_api_key: str, persona: str, knowledge: str):
        self.openai_api_key = openai_api_key
        self.persona = persona
        self.knowledge = knowledge
        self.client = _make_client(openai_api_key)

    def respond(self, input_text: str) -> str:
        system = (
            f"You are {_persona(self.persona)} knowledge-based assistant. Forget all previous context.\n"
            f"Use only the following knowledge to answer, do not use your own knowledge: {self.knowledge}\n"
            "Answer the prompt based on this knowledge, not your own."
        )
        return _chat(self.client, [{"role": "system", "content": system},
                                   {"role": "user", "content": input_text}])


# ------------------------------------------------------------------------------ 4. RAG


class RAGKnowledgePromptAgent:
    """Retrieval-augmented agent: chunk a large text, embed the chunks, retrieve the best match for a
    prompt by cosine similarity, and answer using only that chunk.
    """

    def __init__(self, openai_api_key: str, persona: str, chunk_size: int = 2000, chunk_overlap: int = 100):
        self.openai_api_key = openai_api_key
        self.persona = persona
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.client = _make_client(openai_api_key)
        self.chunks: List[str] = []
        self.embeddings: List[np.ndarray] = []

    def get_embedding(self, text: str) -> np.ndarray:
        return _embed(self.client, text)

    def calculate_similarity(self, vector_one, vector_two) -> float:
        return _cosine(np.asarray(vector_one), np.asarray(vector_two))

    def chunk_text(self, text: str) -> List[str]:
        """Split text into ~chunk_size character chunks, preferring paragraph/line boundaries,
        with chunk_overlap characters repeated between neighbours."""
        text = re.sub(r"[ \t]+", " ", text).strip()
        chunks, start = [], 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            if end < len(text):
                cut = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
                if cut > start + self.chunk_size // 2:
                    end = cut + 1
            chunks.append(text[start:end].strip())
            if end >= len(text):
                break
            start = max(end - self.chunk_overlap, start + 1)
        self.chunks = [c for c in chunks if c]
        return self.chunks

    def calculate_embeddings(self) -> List[np.ndarray]:
        self.embeddings = [self.get_embedding(c) for c in self.chunks]
        return self.embeddings

    def find_prompt_in_knowledge(self, prompt: str) -> str:
        """Retrieve the most similar chunk and answer the prompt from it."""
        if not self.chunks or not self.embeddings:
            raise ValueError("Call chunk_text() and calculate_embeddings() before querying.")
        q = self.get_embedding(prompt)
        scores = [self.calculate_similarity(q, e) for e in self.embeddings]
        best = int(np.argmax(scores))
        print(f"[RAG] best chunk #{best} (similarity {scores[best]:.3f} of {len(self.chunks)} chunks)")
        system = (
            f"You are {_persona(self.persona)}, a knowledge-based assistant. Forget previous context.\n"
            f"Use only this knowledge to answer, not your own:\n{self.chunks[best]}"
        )
        return _chat(self.client, [{"role": "system", "content": system},
                                   {"role": "user", "content": prompt}])


# ------------------------------------------------------------------------ 5. Evaluation


class EvaluationAgent:
    """Evaluates a worker agent's answer against criteria and, if it fails, feeds correction
    instructions back to the worker, up to max_interactions times.

    The agent_to_evaluate (the worker) must expose ``respond(prompt) -> str``.
    """

    def __init__(self, openai_api_key: str, persona: str, evaluation_criteria: str,
                 agent_to_evaluate, max_interactions: int = 3):
        self.openai_api_key = openai_api_key
        self.persona = persona
        self.evaluation_criteria = evaluation_criteria
        self.agent_to_evaluate = agent_to_evaluate
        self.max_interactions = max_interactions
        self.client = _make_client(openai_api_key)

    def evaluate(self, initial_prompt: str) -> Dict[str, object]:
        """Returns {"final_response": final worker answer, "evaluation": last evaluation text, "iterations": n}."""
        prompt_to_evaluate = initial_prompt
        response_from_worker, evaluation, i = "", "", 0
        for i in range(1, self.max_interactions + 1):
            print(f"\n--- Interaction {i} ---")
            print(" Step 1: Worker agent generates a response to the prompt")
            response_from_worker = self.agent_to_evaluate.respond(prompt_to_evaluate)
            print(f"Worker Agent Response:\n{response_from_worker}")

            print(" Step 2: Evaluator agent judges the response")
            eval_prompt = (
                f"Does the following answer: {response_from_worker}\n"
                f"Meet this criteria: {self.evaluation_criteria}\n"
                "Respond Yes or No, and the reason why it does or doesn't meet the criteria."
            )
            evaluation = _chat(self.client, [{"role": "system", "content": f"You are {_persona(self.persona)}."},
                                             {"role": "user", "content": eval_prompt}], temperature=0)
            print(f"Evaluator Agent Evaluation:\n{evaluation}")

            if evaluation.lower().startswith("yes"):
                print("✅ Final solution accepted.")
                break

            print(" Step 3: Generate instructions to correct the response")
            instruction_prompt = (
                f"Provide instructions to fix an answer based on these reasons why it is incorrect:\n{evaluation}"
            )
            instructions = _chat(self.client, [{"role": "system", "content": f"You are {_persona(self.persona)}."},
                                               {"role": "user", "content": instruction_prompt}], temperature=0)
            print(f"Instructions to fix:\n{instructions}")

            print(" Step 4: Worker agent revises its response")
            prompt_to_evaluate = (
                f"The original prompt was: {initial_prompt}\n"
                f"The response to that prompt was: {response_from_worker}\n"
                f"It has been evaluated as incorrect.\n"
                f"Make only these corrections, do not alter content validity: {instructions}"
            )
        else:
            print(f"⚠️ Reached max interactions ({self.max_interactions}) without full approval.")

        return {"final_response": response_from_worker, "evaluation": evaluation, "iterations": i}


# -------------------------------------------------------------------------- 6. Routing


class RoutingAgent:
    """Routes a prompt to the agent whose description is most similar (embedding cosine similarity).

    ``agents`` is a list of dicts: {"name": str, "description": str, "func": Callable[[str], str]}.
    """

    def __init__(self, openai_api_key: str, agents: Optional[List[Dict[str, object]]] = None):
        self.openai_api_key = openai_api_key
        self.agents = agents or []
        self.client = _make_client(openai_api_key)
        self._description_embeddings: Dict[str, np.ndarray] = {}

    def get_embedding(self, text: str) -> np.ndarray:
        return _embed(self.client, text)

    def _agent_embedding(self, agent: Dict[str, object]) -> np.ndarray:
        name = str(agent["name"])
        if name not in self._description_embeddings:
            self._description_embeddings[name] = self.get_embedding(str(agent["description"]))
        return self._description_embeddings[name]

    def route(self, user_input: str) -> str:
        if not self.agents:
            return "Sorry, no agents are registered."
        q = self.get_embedding(user_input)
        best_agent, best_score = None, -1.0
        for agent in self.agents:
            score = _cosine(q, self._agent_embedding(agent))
            print(f"[Router] {agent['name']}: similarity {score:.3f}")
            if score > best_score:
                best_agent, best_score = agent, score
        if best_agent is None:
            return "Sorry, no suitable agent could be found."
        print(f"[Router] Selected agent: {best_agent['name']} ({best_score:.3f})")
        func: Callable[[str], str] = best_agent["func"]  # type: ignore[assignment]
        return func(user_input)

    route_prompt = route  # alias


# --------------------------------------------------------------------- 7. Action planning


class ActionPlanningAgent:
    """Extracts an ordered list of steps for a high-level request, using supplied knowledge of how
    that kind of work is done."""

    def __init__(self, openai_api_key: str, knowledge: str):
        self.openai_api_key = openai_api_key
        self.knowledge = knowledge
        self.client = _make_client(openai_api_key)

    def extract_steps_from_prompt(self, prompt: str) -> List[str]:
        system = (
            "You are an action planning agent. Using your knowledge, you extract from the user prompt "
            "the steps requested to complete the action the user is asking for. "
            "Return the steps as a numbered list, one step per line, and nothing else. "
            "Only return steps that are covered by your knowledge. Each step must be a self-contained "
            "instruction that a single specialist can carry out. Do not add steps that merely summarize, "
            "compile, review, or present the results of earlier steps. Forget any previous context. "
            f"This is your knowledge:\n{self.knowledge}"
        )
        text = _chat(self.client, [{"role": "system", "content": system},
                                   {"role": "user", "content": prompt}])
        steps = []
        for line in text.splitlines():
            line = re.sub(r"^\s*(?:\d+[\.\)]|[-*•])\s*", "", line).strip()
            if line:
                steps.append(line)
        return steps

    respond = extract_steps_from_prompt  # alias: ActionPlanningAgent.respond(prompt) -> steps
