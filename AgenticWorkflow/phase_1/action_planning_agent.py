# Test script for ActionPlanningAgent
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
openai_api_key = os.getenv("OPENAI_API_KEY")

from workflow_agents.base_agents import ActionPlanningAgent

knowledge = """
# Fried egg
1. Heat a pan with some oil or butter
2. Crack the egg into the pan
3. Cook until the white is set, then remove from the pan

# Scrambled eggs
1. Crack the eggs into a bowl
2. Beat the eggs with a fork until mixed
3. Heat a pan with butter or oil over medium heat
4. Add the eggs to the pan and stir gently as they cook
5. Remove from heat when eggs are just set but still moist
6. Season with salt and pepper and serve

# Boiled egg
1. Place eggs in a pot and cover with cold water
2. Bring to a boil, then cook for 8-10 minutes
3. Cool in cold water and peel
"""

action_planning_agent = ActionPlanningAgent(openai_api_key, knowledge)

prompt = "One morning I wanted to have scrambled eggs"
steps = action_planning_agent.extract_steps_from_prompt(prompt)

print(f"Prompt: {prompt}")
print("Extracted action steps:")
for i, step in enumerate(steps, 1):
    print(f"  {i}. {step}")
