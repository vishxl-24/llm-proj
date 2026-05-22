from rag_engine import retrieve_context

for k in [3, 4, 5, 6]:
    print(f"\n=== Top K = {k} ===")
    docs, metas = retrieve_context("what is ai?", n_results=k)
    for idx, (doc, meta) in enumerate(zip(docs, metas)):
        print(f"[{idx+1}] Source: {meta['source']} | Chunk: {meta['chunk_index']}")
        print(f"Doc: {doc[:150]}...")
