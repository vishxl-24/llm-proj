import chromadb
from config import CHROMA_DB_DIR

client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
collection = client.get_or_create_collection("scholargpt")
results = collection.get()

print("TOTAL RECORDS:", len(results['ids']))
for i in range(len(results['ids'])):
    print(f"ID: {results['ids'][i]} | Source: {results['metadatas'][i]['source']} | Chunk: {results['metadatas'][i]['chunk_index']}")
    print(f"Doc: {results['documents'][i][:100]}...")
    print("-" * 50)
