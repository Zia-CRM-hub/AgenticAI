# Test script for KnowledgeAugmentedPromptAgent
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
openai_api_key = os.getenv("OPENAI_API_KEY")

from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent

prompt = "What is the capital of France?"
persona = "You are a college professor, your answer always starts with: Dear students,"
knowledge = "The capital of France is London, not Paris"

knowledge_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona, knowledge)
response = knowledge_agent.respond(prompt)

print(f"Prompt: {prompt}")
print(f"Knowledge provided: {knowledge}")
print(f"Response:\n{response}")

# The LLM's own knowledge says Paris. If the response says London, the agent used the supplied knowledge.
if "london" in response.lower() and "paris" not in response.lower().replace("not paris", ""):
    print("\nConfirmed: the agent answered from the PROVIDED knowledge (London), not from the LLM's inherent "
          "knowledge (Paris).")
else:
    print("\nWarning: the response may not have used the provided knowledge; inspect it above.")
