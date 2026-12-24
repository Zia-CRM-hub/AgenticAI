# Reflection: Agentic Workflow for Project Management

## Strengths
- **Reusable building blocks.** The seven agents in `workflow_agents/base_agents.py` are small and
  independent. The Email Router workflow is just a composition of four of them, so a new product
  only needs a new spec and new `workflow_prompt`.
- **Built-in quality control.** Each team (worker + `EvaluationAgent`) loops until its output matches a
  required format. This gave consistent user stories, features and tasks without hand editing.
- **Grounded output.** `KnowledgeAugmentedPromptAgent` answers from the spec, so stories and tasks refer
  to real requirements (SLA escalation, confidence-threshold fallback, Slack/Teams notifications).

## Limitations
- **The planner is non-deterministic.** `ActionPlanningAgent` sometimes invented an extra "compile the
  plan" step, which the router sent to the wrong team. I fixed it by making the planning knowledge state the
  three steps explicitly and that the plan is assembled automatically afterwards.
- **Evaluation is only as strict as the evaluator.** The LLM judge accepted features without the literal
  "Feature Name:" label until the worker's knowledge spelled out the labels. Format checks like this are better
  done with deterministic code (regex/schema) alongside the LLM judge.
- **Routing by embedding similarity is coarse.** Similarity scores between step text and role descriptions
  were close (0.5 to 0.7), so vague steps could route wrongly.
- **Context is shared through side effects.** Later teams see earlier output because support functions
  append it to the next agent's knowledge. It works, but it is hidden state.

## One improvement
Replace the free-text hand-off with structured output: have each team return JSON validated by Pydantic
(stories, features, tasks with IDs). Format checks then become deterministic, features could reference real story
IDs, and tasks could be linked to stories programmatically. The `EvaluationAgent` would then judge only quality
(coverage, clarity) instead of formatting.
