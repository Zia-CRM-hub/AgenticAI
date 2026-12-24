# Test script for RoutingAgent
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
openai_api_key = os.getenv("OPENAI_API_KEY")

from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent, RoutingAgent

persona = "You are a college professor"

texas_knowledge = "You know everything about Texas"
texas_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona, texas_knowledge)

europe_knowledge = "You know everything about Europe"
europe_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona, europe_knowledge)

math_knowledge = ("You are a college math professor. Solve math word problems. Compute the result and "
                  "show the calculation step by step, e.g. total days = stories x days per story.")
math_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona, math_knowledge)

routing_agent = RoutingAgent(openai_api_key, [])
routing_agent.agents = [
    {
        "name": "texas agent",
        "description": "Answer a question about Texas",
        "func": lambda x: texas_agent.respond(x),
    },
    {
        "name": "europe agent",
        "description": "Answer a question about Europe",
        "func": lambda x: europe_agent.respond(x),
    },
    {
        "name": "math agent",
        "description": "When a prompt contains numbers, quantities or a calculation, compute the result",
        "func": lambda x: math_agent.respond(x),
    },
]

for prompt in ["Tell me about the history of Rome, Texas",
               "Tell me about the history of Rome, Italy",
               "One story takes 2 days, and there are 20 stories"]:
    print(f"\n=== Prompt: {prompt}")
    print(f"Response: {routing_agent.route(prompt)}")
