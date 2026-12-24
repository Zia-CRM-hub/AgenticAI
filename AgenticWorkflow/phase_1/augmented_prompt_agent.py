# Test script for AugmentedPromptAgent
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
openai_api_key = os.getenv("OPENAI_API_KEY")

from workflow_agents.base_agents import AugmentedPromptAgent

prompt = "What is the capital of France?"
persona = "a college professor; your answers always start with: Dear students,"

augmented_agent = AugmentedPromptAgent(openai_api_key, persona)
augmented_agent_response = augmented_agent.respond(prompt)

print(f"Prompt: {prompt}")
print(f"Persona: {persona}")
print(f"Augmented agent response:\n{augmented_agent_response}")

# Knowledge used: the agent still relies on the LLM's general world knowledge (it was given no extra
# knowledge), so it correctly answers that the capital of France is Paris.
# Effect of the persona: the system prompt makes the model adopt the professor persona, so the answer is
# phrased as a lecture opening with "Dear students," instead of the plain one-line answer the
# DirectPromptAgent gives. The persona changes tone and style, not the underlying facts.
print("\nKnowledge used: general LLM knowledge. Persona effect: the answer is delivered in the professor's "
      "voice (starting with 'Dear students,') while the facts are unchanged.")
