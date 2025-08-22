from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os
import numpy as np
import openai

openai.api_key = ""  # <-- 
def ask_ai(query):
    response = openai.chat.completions.create(
        model="gpt-5-nano",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": query}
        ],
        max_tokens=200,
        temperature=0.7# text creativity 
    )
    return response.choices[0].message.content.strip()

model = SentenceTransformer('all-MiniLM-L6-v2')

cache_file = "query_cache.pkl"
if os.path.exists(cache_file):
    with open(cache_file, "rb") as f:
        cache = pickle.load(f)
    print("Cache loaded.")
else:
    cache = {"queries": [], "answers": [], "embeddings": []}
    print("Cache initialized.")

if len(cache["embeddings"]) > 0:
    dim = len(cache["embeddings"][0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(cache["embeddings"]).astype('float32'))
else:
    index = None

def get_answer(query, top_k=1, similarity_threshold=0.75):
    global index   
    query_vec = model.encode([query]).astype('float32')
    
    if index is not None:
        distances, indices = index.search(query_vec, top_k)
        sim = 1 - distances[0][0]  
        if sim >= similarity_threshold:
            print("Answer fetched from cache.")
            return cache["answers"][indices[0][0]]

    answer = ask_ai(query)
    print("Answer fetched from AI.")
  
    cache["queries"].append(query)
    cache["answers"].append(answer)
    cache["embeddings"].append(query_vec[0])
 
    if index is None:
        index = faiss.IndexFlatL2(len(query_vec[0]))
        index.add(np.array([query_vec[0]]).astype('float32'))
    else:
        index.add(np.array([query_vec[0]]).astype('float32'))
    
    with open(cache_file, "wb") as f:
        pickle.dump(cache, f)
    
    return answer

while True:
    user_input = input("\nEnter your question (or type 'exit' to quit): ")
    if user_input.lower() == "exit":
        print("Goodbye!")
        break
    answer = get_answer(user_input)
    print("Answer:", answer)
