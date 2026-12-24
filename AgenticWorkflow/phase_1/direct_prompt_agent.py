# Test script for DirectPromptAgent
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
openai_api_key = os.getenv("OPENAI_API_KEY")

from workflow_agents.base_agents import DirectPromptAgent

direct_agent = DirectPromptAgent(openai_api_key)

prompt = "What is the Capital of France?"
direct_agent_response = direct_agent.respond(prompt)

print(f"Prompt: {prompt}")
print(f"Response: {direct_agent_response}")

# Knowledge source: the DirectPromptAgent sends the prompt to the LLM with no system prompt, persona or
# supplied context, so the answer comes purely from the general world knowledge the gpt-4.1-mini model
# learned during training.
print("\nKnowledge source: the agent used only the general knowledge built into the LLM (gpt-4.1-mini); "
      "no persona or external knowledge was supplied.")
