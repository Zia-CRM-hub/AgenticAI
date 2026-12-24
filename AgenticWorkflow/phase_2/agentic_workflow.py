"""Agentic workflow for technical project management (pilot: Email Router).

Flow: a TPM prompt -> ActionPlanningAgent extracts the workflow steps -> RoutingAgent sends each step
to the right team (Product Manager / Program Manager / Development Engineer). Each team is a
KnowledgeAugmentedPromptAgent (worker) checked by an EvaluationAgent. The results are assembled into a
single consolidated project plan.
"""
# TODO 1: Import the agents
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from workflow_agents.base_agents import (
    ActionPlanningAgent,
    EvaluationAgent,
    KnowledgeAugmentedPromptAgent,
    RoutingAgent,
)

# TODO 2: Load the OpenAI API key
from dotenv import load_dotenv

HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(HERE, ".env"))
openai_api_key = os.getenv("OPENAI_API_KEY")

# TODO 3: Load the product specification
with open(os.path.join(HERE, "Product-Spec-Email-Router.txt"), encoding="utf-8") as f:
    product_spec = f.read()

# ---------------------------------------------------------------------------------------------
# Action Planning Agent
# ---------------------------------------------------------------------------------------------
knowledge_action_planning = (
    "Stories are defined from a product spec by identifying a persona, an action, and a desired outcome "
    "for each story. Each story represents a specific functionality of the product described in the "
    "specification. \n"
    "Features are defined by grouping related user stories. \n"
    "Tasks are defined for each story and represent the engineering work required to develop the product. \n"
    "A development Plan for a product contains all these components. \n"
    "Planning is done in three ordered steps, each handled by a different specialist: "
    "(1) define the user stories, (2) group the user stories into product features, "
    "(3) define the engineering tasks for the user stories. "
    "These are the only steps. The final plan is assembled automatically afterwards, so never add a step "
    "to compile, summarize, review or present the results."
)

# TODO 4: Instantiate the action planning agent
action_planning_agent = ActionPlanningAgent(openai_api_key, knowledge_action_planning)

# ---------------------------------------------------------------------------------------------
# Product Manager - Knowledge Augmented Prompt Agent
# ---------------------------------------------------------------------------------------------
persona_product_manager = "You are a Product Manager, you are responsible for defining the user stories for a product."
# TODO 5: Complete the knowledge string by appending the product spec
knowledge_product_manager = (
    "Stories are defined by writing sentences with a persona, an action, and a desired outcome. "
    "The sentences always start with: As a "
    "Write several stories for the product spec below, where the personas are the different users of the "
    "product. \n"
    "Product spec:\n" + product_spec
)
# TODO 6: Instantiate the product manager knowledge agent
product_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key, persona_product_manager, knowledge_product_manager
)

# ---------------------------------------------------------------------------------------------
# Product Manager - Evaluation Agent
# ---------------------------------------------------------------------------------------------
# TODO 7: Define the persona and criteria, then instantiate the evaluation agent
persona_product_manager_eval = "You are an evaluation agent that checks the answers of other worker agents"
evaluation_criteria_product_manager = (
    "The answer should be stories that follow the following structure: "
    "As a [type of user], I want [an action or feature] so that [benefit/value]."
)
product_manager_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona_product_manager_eval,
    evaluation_criteria_product_manager,
    product_manager_knowledge_agent,
    max_interactions=3,
)

# ---------------------------------------------------------------------------------------------
# Program Manager - Knowledge Augmented Prompt Agent
# ---------------------------------------------------------------------------------------------
persona_program_manager = "You are a Program Manager, you are responsible for defining the features for a product."
knowledge_program_manager = (
    "Features of a product are defined by organizing similar user stories into cohesive groups. "
    "Each feature has a name, a description, its key functionality and the user benefit. "
    "Write every feature with exactly these labelled lines: "
    "Feature Name:, Description:, Key Functionality:, User Benefit:"
)
program_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key, persona_program_manager, knowledge_program_manager
)

# ---------------------------------------------------------------------------------------------
# Program Manager - Evaluation Agent
# ---------------------------------------------------------------------------------------------
persona_program_manager_eval = "You are an evaluation agent that checks the answers of other worker agents."
# TODO 8: Instantiate the program manager evaluation agent
program_manager_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona_program_manager_eval,
    "The answer should be product features that follow the following structure: "
    "Feature Name: A clear, concise title that identifies the capability\n"
    "Description: A brief explanation of what the feature does and its purpose\n"
    "Key Functionality: The specific capabilities or actions the feature provides\n"
    "User Benefit: How this feature creates value for the user",
    program_manager_knowledge_agent,
    max_interactions=3,
)

# ---------------------------------------------------------------------------------------------
# Development Engineer - Knowledge Augmented Prompt Agent
# ---------------------------------------------------------------------------------------------
persona_dev_engineer = "You are a Development Engineer, you are responsible for defining the development tasks for a product."
knowledge_dev_engineer = (
    "Development tasks are defined by identifying what needs to be built to implement each user story. "
    "Each task has a unique ID, a title, the related user story, a detailed technical description, "
    "acceptance criteria, an effort estimate and its dependencies. "
    "Write every task with exactly these labelled lines: Task ID:, Task Title:, Related User Story:, "
    "Description:, Acceptance Criteria:, Estimated Effort:, Dependencies:"
)
development_engineer_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key, persona_dev_engineer, knowledge_dev_engineer
)

# ---------------------------------------------------------------------------------------------
# Development Engineer - Evaluation Agent
# ---------------------------------------------------------------------------------------------
persona_dev_engineer_eval = "You are an evaluation agent that checks the answers of other worker agents."
# TODO 9: Instantiate the development engineer evaluation agent
development_engineer_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona_dev_engineer_eval,
    "The answer should be tasks following this exact structure: "
    "Task ID: A unique identifier  for tracking purposes\n"
    "Task Title: Brief description of the specific development work\n"
    "Related User Story: Reference to the parent user story\n"
    "Description: Detailed explanation of the technical work required\n"
    "Acceptance Criteria: Specific requirements that must be met for completion\n"
    "Estimated Effort: Time or complexity estimation\n"
    "Dependencies: Any tasks that must be completed first",
    development_engineer_knowledge_agent,
    max_interactions=3,
)

# ---------------------------------------------------------------------------------------------
# Support functions (TODO 11) - called by the routing agent
# ---------------------------------------------------------------------------------------------
# Outputs of each team, kept so the final plan can be assembled and later teams can build on earlier ones.
plan_sections = {"user_stories": [], "product_features": [], "engineering_tasks": []}


def product_manager_support_function(query: str) -> str:
    """Product Manager team: worker generates user stories, evaluation agent checks their format."""
    final_response = product_manager_evaluation_agent.evaluate(query)["final_response"]
    plan_sections["user_stories"].append(final_response)
    # Later teams build on these stories: add them to their knowledge.
    for agent in (program_manager_knowledge_agent, development_engineer_knowledge_agent):
        agent.knowledge += f"\n\nUser stories already defined for this product:\n{final_response}"
    return final_response


def program_manager_support_function(query: str) -> str:
    """Program Manager team: worker defines product features, evaluation agent checks their format."""
    final_response = program_manager_evaluation_agent.evaluate(query)["final_response"]
    plan_sections["product_features"].append(final_response)
    development_engineer_knowledge_agent.knowledge += (
        f"\n\nProduct features already defined for this product:\n{final_response}"
    )
    return final_response


def development_engineer_support_function(query: str) -> str:
    """Development Engineer team: worker defines engineering tasks, evaluation agent checks their format."""
    final_response = development_engineer_evaluation_agent.evaluate(query)["final_response"]
    plan_sections["engineering_tasks"].append(final_response)
    return final_response


# ---------------------------------------------------------------------------------------------
# Routing Agent (TODO 10)
# ---------------------------------------------------------------------------------------------
routing_agent = RoutingAgent(openai_api_key, [])
routing_agent.agents = [
    {
        "name": "Product Manager",
        "description": "Responsible for defining product personas and user stories only. "
                       "Does not define features or tasks. Does not group stories",
        "func": lambda x: product_manager_support_function(x),
    },
    {
        "name": "Program Manager",
        "description": "Responsible for defining product features by grouping related user stories "
                       "into cohesive features. Does not write user stories or engineering tasks",
        "func": lambda x: program_manager_support_function(x),
    },
    {
        "name": "Development Engineer",
        "description": "Responsible for defining development tasks for user stories: task ID, title, "
                       "technical description, acceptance criteria, effort estimate and dependencies. "
                       "Does not define user stories or features",
        "func": lambda x: development_engineer_support_function(x),
    },
]

# ---------------------------------------------------------------------------------------------
# Run the workflow (TODO 12)
# ---------------------------------------------------------------------------------------------
print("\n*** Workflow execution started ***\n")
# A realistic "golden prompt" a TPM might use
workflow_prompt = (
    "Create a complete development plan for the Email Router product: define the user stories, "
    "group them into product features, and define the engineering tasks."
)
print(f"Task to complete in this workflow, workflow prompt = {workflow_prompt}")

print("\nDefining workflow steps from the workflow prompt")
workflow_steps = action_planning_agent.extract_steps_from_prompt(workflow_prompt)
print(f"Workflow steps ({len(workflow_steps)}):")
for i, s in enumerate(workflow_steps, 1):
    print(f"  {i}. {s}")

completed_steps = []
for step in workflow_steps:
    print(f"\n==================== Processing step: {step}")
    try:
        result = routing_agent.route(step)
    except Exception as error:  # e.g. API timeout: record it and keep the workflow going
        result = f"[ERROR] Step failed and was skipped: {error}"
        print(result)
    completed_steps.append(result)
    print(f"\n---- Result of step: {step}\n{result}")

# Consolidated project plan with labelled sections (not just the last step)
def _section(title: str, items: list) -> str:
    body = "\n\n".join(items) if items else "(no output produced for this section)"
    return f"{'=' * 100}\n{title}\n{'=' * 100}\n{body}\n"


print("\n\n" + "#" * 100)
print("FINAL PROJECT PLAN: EMAIL ROUTER")
print("#" * 100 + "\n")
print(_section("USER STORIES", plan_sections["user_stories"]))
print(_section("PRODUCT FEATURES", plan_sections["product_features"]))
print(_section("ENGINEERING TASKS", plan_sections["engineering_tasks"]))
print("\n*** Workflow execution completed ***")
