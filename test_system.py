import os
from config import AppConfig, NOTES_DIR
from mcp_server import call_tool, auto_detect_and_call_tools
from pdf_parser import chunk_text
from rag_engine import (
    ingest_file_via_mcp, 
    retrieve_context, 
    build_grounding_prompt, 
    generate_answer,
    get_chroma_collection
)

def run_tests():
    print("==================================================")
    print("[START] RUNNING SCHOLARGPT SYSTEM INTEGRATION TESTS")
    print("==================================================")
    
    # Test 1: Chunking
    print("\n[Test 1] Testing Chunking...")
    sample_text = "This is a sentence that we want to chunk. " * 20
    chunks = chunk_text(sample_text, chunk_size=100, chunk_overlap=10)
    print(f"-> Generated {len(chunks)} chunks.")
    assert len(chunks) > 0, "Chunking failed to generate chunks!"
    print("-> Chunk 1 Snippet:", chunks[0])
    
    # Test 2: MCP Tool simulation
    print("\n[Test 2] Testing MCP Tool Simulation...")
    calc_res = call_tool("calculator", 12.5, 7.5)
    print(f"-> calculator(12.5, 7.5) = {calc_res}")
    assert calc_res == 20, "Calculator failed!"
    
    student_res = call_tool("get_student_data")
    print(f"-> student_data = {student_res}")
    assert student_res['name'] == "Suraj", "Student data name mismatch!"
    
    # Test 3: Auto Routing
    print("\n[Test 3] Testing Query Auto-routing to Tools...")
    triggered, calc_route = auto_detect_and_call_tools("Can you add 15 and 35 using the calculator?")
    print(f"-> Triggered: {triggered}")
    print(f"-> Result: {calc_route}")
    assert triggered is True, "Auto-routing failed to detect calculator query!"
    
    # Test 4: RAG Ingestion Pipeline
    print("\n[Test 4] Testing RAG Ingestion...")
    # Ingest a sample note
    note_file = "ai_overview.txt"
    ingest_res = ingest_file_via_mcp(note_file)
    print(f"-> Ingestion outcome: {ingest_res}")
    
    collection = get_chroma_collection()
    count = collection.count()
    print(f"-> Vector DB total chunks: {count}")
    assert count > 0, "No chunks found in ChromaDB after ingestion!"
    
    # Test 5: Context Retrieval & Grounding
    print("\n[Test 5] Testing Retrieval and Grounding Prompt...")
    query = "What is Deep Learning?"
    docs, metas = retrieve_context(query, n_results=1)
    print(f"-> Retrieved {len(docs)} document chunks.")
    assert len(docs) > 0, "Failed to retrieve documents for query!"
    print(f"-> Retrieved chunk: {docs[0]}")
    
    contexts = list(zip(docs, metas))
    prompt = build_grounding_prompt(query, contexts)
    print("-> Grounding Prompt built successfully.")
    
    # Test 6: Generation (Mock LLM)
    print("\n[Test 6] Testing Generation with Mock LLM...")
    AppConfig.LLM_MODE = "Mock"
    # Query something inside context
    q_hallucination = "How does RAG reduce hallucinations?"
    # Add dummy context to trigger simulated response matching query
    prompt_hallucination = build_grounding_prompt(q_hallucination, [("RAG reduces hallucinations by grounding...", {"source": "manual", "chunk_index": 0})])
    answer = generate_answer(prompt_hallucination)
    print(f"-> Query: {q_hallucination}")
    print(f"-> Answer: {answer}")
    assert "hallucinations" in answer.lower(), "Mock generation failed!"
    
    print("\n==================================================")
    print("[SUCCESS] ALL TESTS PASSED SUCCESSFULLY!")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
