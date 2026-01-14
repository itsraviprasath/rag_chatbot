import os
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# 1) load sentence transformer
model = SentenceTransformer('all-mpnet-base-v2')

# 2) read docs
paths = [f"docs/{f}" for f in os.listdir("docs")]
texts = []
for path in paths:
    with open(path,'r',encoding='utf-8') as f:
        texts.append(f.read())

# 3) embed docs
embeddings = model.encode(texts)

# 4) create FAISS index
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(np.array(embeddings))

# 5) save
faiss.write_index(index, "index.faiss")
np.save("texts.npy", np.array(texts))
print("Index built!")
