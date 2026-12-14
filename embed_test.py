import ollama

result = ollama.embed(model="nomic-embed-text", input="What is gradient descent?")
vector = result["embeddings"][0]

print("Length of the vector:", len(vector))
print("First 5 numbers:", vector[:5])