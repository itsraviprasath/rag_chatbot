import numpy as np
import faiss
import ollama
from sentence_transformers import SentenceTransformer

# Load FAISS index and documents
index = faiss.read_index("index.faiss")
texts = np.load("texts.npy", allow_pickle=True)

# Load embedding model
embed_model = SentenceTransformer("all-mpnet-base-v2")

def retrieve(query, k=3):
    query_embedding = embed_model.encode([query])
    distances, indices = index.search(query_embedding, k)
    return [texts[i] for i in indices[0]]

def chat(query):
    retrieved_docs = retrieve(query)
    context = "\n\n---\n\n".join(retrieved_docs)

    prompt = f"""
You must answer ONLY using the context below.
If the answer is not found, reply with:
"Answer not found in the provided context."

CONTEXT:
{context}

QUESTION:
{query}
"""

    response = ollama.generate(
        model="deepseek-r1:7b",
        prompt=prompt,
        stream=False
    )

    print("\nResponse:")
    print(response["response"])

if __name__ == "__main__":
    while True:
        user_query = input("\nAsk a question (or type 'exit'): ")
        if user_query.lower() == "exit":
            break
        chat(user_query)
