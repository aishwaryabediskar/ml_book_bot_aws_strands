import json
import logging

import ollama

from chunk import load_chunks

logging.getLogger("pypdf").setLevel(logging.ERROR)   # hide font warnings

EMBED_MODEL = "nomic-embed-text"
BATCH_SIZE = 32

chunks = load_chunks("ml_book.pdf")
print("Chunks to store:", len(chunks))

for start in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[start:start + BATCH_SIZE]
    result = ollama.embed(model=EMBED_MODEL,
                          input=["search_document: " + c["text"] for c in batch])
    for chunk, vector in zip(batch, result["embeddings"]):
        chunk["embedding"] = vector
    print(f"Embedded {min(start + BATCH_SIZE, len(chunks))} / {len(chunks)}")

with open("book_index.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f)

print("Done! Saved to book_index.json")