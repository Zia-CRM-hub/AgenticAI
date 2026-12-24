# Test script for RAGKnowledgePromptAgent
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
openai_api_key = os.getenv("OPENAI_API_KEY")

from workflow_agents.base_agents import RAGKnowledgePromptAgent

persona = "You are a knowledgeable assistant answering questions about the fictional city of AgentsVille."
# A multi-topic text so retrieval has to pick the right chunk (small chunk_size forces several chunks).
text = """AgentsVille Transport Guide
The AgentsVille Metro runs four lines (Red, Blue, Green, Gold) from 5:00 to 23:30. A single ticket costs 3 credits and a day pass costs 8 credits. Children under 6 travel free. The Red line connects the airport to Central Station in 22 minutes.

AgentsVille Food Guide
The Old Market hosts more than 60 street food stalls and is open daily from 11:00 to 21:00. The local specialty is saffron dumplings served with plum sauce. The best-rated restaurant is the Copper Kettle, famous for its slow-cooked lentil stew. Vegetarian options are available at almost every stall.

AgentsVille History
AgentsVille was founded in 1412 by river traders. The original city wall was torn down in 1850 and replaced by the Ring Boulevard. The Clock Tower, finished in 1893, is the city's best-known landmark and chimes every hour.

AgentsVille Weather
Summers are warm with an average high of 27 C, and thunderstorms are common in late June. Winters are mild, rarely falling below 2 C. The rainiest month is September."""

rag_agent = RAGKnowledgePromptAgent(openai_api_key, persona, chunk_size=350, chunk_overlap=40)
chunks = rag_agent.chunk_text(text)
print(f"Text split into {len(chunks)} chunks.")
rag_agent.calculate_embeddings()

for prompt in ["How much does a Metro day pass cost?",
               "What is the local specialty food?",
               "When was the Clock Tower finished?"]:
    print(f"\nPrompt: {prompt}")
    print(f"Response: {rag_agent.find_prompt_in_knowledge(prompt)}")
