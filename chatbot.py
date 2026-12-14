import json

import numpy as np
import ollama
from strands import Agent, tool
from strands.models.ollama import OllamaModel

# ---------- Settings ----------
CHAT_MODEL = "qwen2.5:7b"          # must support tool calling
EMBED_MODEL = "nomic-embed-text"
TOP_K = 4                        # how many passages to fetch per search

# ---------- Load the book index built in step 4 ----------
with open("book_index.json", encoding="utf-8") as f:
    chunks = json.load(f)
vectors = np.array([c["embedding"] for c in chunks])
vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


# ---------- The tool: search the book ----------
@tool
def search_book(query: str) -> str:
    """Search the Machine Learning book for passages related to a query.

    Args:
        query: What to look for, e.g. "how does gradient descent work".
    """
    q = ollama.embed(model=EMBED_MODEL, input="search_query: " + query)
    q_vec = np.array(q["embeddings"][0])
    q_vec = q_vec / np.linalg.norm(q_vec)

    scores = vectors @ q_vec
    best = np.argsort(scores)[::-1][:TOP_K]

    passages = [f"[Page {chunks[i]['page']}]\n{chunks[i]['text']}" for i in best]
    pages = sorted({chunks[i]['page'] for i in best})
    print(f"  (searched pages: {', '.join(map(str, pages))})")
    return "\n\n".join(passages)


# ---------- The agent ----------
SYSTEM_PROMPT = """You are a study assistant for a Machine Learning book.
Use the search_book tool to look up every question before answering.
Never write the tool call as text; just use the tool.
Answer ONLY using the passages returned by the tool.
Mention the page numbers you used, like (page 25).
If the passages don't contain the answer, say you couldn't find it in the book.
Explain in simple, clear language."""

model = OllamaModel(host="http://localhost:11434", model_id=CHAT_MODEL, temperature=0.1)

agent = Agent(model=model, system_prompt=SYSTEM_PROMPT, tools=[search_book])


# ---------- Chat loop ----------
print("ML Book Chatbot. Ask a question, or type 'exit' to quit.\n")
while True:
    question = input("You: ").strip()
    if question.lower() in ("exit", "quit"):
        break
    if not question:
        continue
    print("Bot: ", end="", flush=True)
    agent(question)
    print("\n")