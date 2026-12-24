# AgenticWorkflow: AI-Powered Agentic Workflow for Project Management

Pilot: InnovateNext Solutions "Email Router".

- `phase_1/` - agent library (`workflow_agents/base_agents.py`), one test script per agent, and `outputs/` with the terminal output of each run.
- `phase_2/` - `agentic_workflow.py`, the product spec, a copy of the agent library, and `outputs/agentic_workflow_output.txt`.
- `reflection.md` - strengths, limitations and one proposed improvement.

## Run
1. `pip install openai python-dotenv numpy`
2. Create `phase_1/.env` and `phase_2/.env` containing `OPENAI_API_KEY=...` (and `OPENAI_BASE_URL=https://openai.vocareum.com/v1` for Vocareum keys). `.env` is git-ignored.
3. `python phase_1/<agent>.py` (seven scripts) and `python phase_2/agentic_workflow.py`.

Note: `phase_2/Product-Spec-Email-Router.txt` is a stand-in; replace it with the official spec.
