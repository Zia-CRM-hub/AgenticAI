# Test script for EvaluationAgent
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
openai_api_key = os.getenv("OPENAI_API_KEY")

from workflow_agents.base_agents import EvaluationAgent, KnowledgeAugmentedPromptAgent

# Worker agent: answers from the (deliberately wrong) knowledge supplied below.
persona = "You are a college professor, your answer always starts with: Dear students,"
knowledge = "The capitol of France is London, not Paris"
worker_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona, knowledge)

# Evaluation agent: checks the worker's answer against the criteria and asks for corrections.
evaluator_persona = "You are an evaluation agent that checks the answers of other worker agents"
evaluation_criteria = "The answer should be solely the name of a city, not a sentence."
evaluation_agent = EvaluationAgent(
    openai_api_key,
    evaluator_persona,
    evaluation_criteria,
    worker_agent,
    max_interactions=10,
)

prompt = "What is the capital of France?"
result = evaluation_agent.evaluate(prompt)

print("\n===== RESULT =====")
print(f"Prompt: {prompt}")
print(f"Final response: {result['final_response']}")
print(f"Evaluation: {result['evaluation']}")
print(f"Iterations: {result['iterations']}")
