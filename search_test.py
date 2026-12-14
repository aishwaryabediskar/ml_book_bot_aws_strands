import json

import numpy as np
import ollama

# Load the saved chunks and their vectors
with open("book_index.json", encoding="utf-8") as f:
    chunks = json.load(f)
vectors = np.array([c["embedding"] for c in chunks])
vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
print("Chunks loaded:", len(chunks))

question = "What is the difference between supervised and unsupervised learning?"

q = ollama.embed(model="nomic-embed-text", input="search_query: " + question)
q_vec = np.array(q["embeddings"][0])
q_vec = q_vec / np.linalg.norm(q_vec)

scores = vectors @ q_vec                 # similarity of every chunk to the question
best = np.argsort(scores)[::-1][:3]      # positions of the 3 highest scores

for i in best:
    print(f"\n--- Page {chunks[i]['page']} (score {scores[i]:.2f}) ---")
    print(chunks[i]["text"][:400])