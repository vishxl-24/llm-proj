import os
import shutil
import gradio as gr
import pandas as pd
from config import AppConfig, NOTES_DIR
from mcp_server import (
    call_tool,
    auto_detect_and_call_tools,
    get_tool_logs,
    clear_tool_logs,
    mcp_tools
)
from rag_engine import (
    ingest_file_via_mcp,
    reindex_all_notes,
    retrieve_context,
    build_grounding_prompt,
    generate_answer,
    get_chroma_collection,
    load_local_llm_pipeline
)

# Initial ingestion of notes folder on startup
print("Initializing ScholarGPT database index...")
try:
    reindex_all_notes()
    print("Initialization completed.")
except Exception as e:
    print(f"Error during initial indexing: {e}")

# --- Handler Functions ---

def chat_interface_fn(message, history):
    """
    Handles chatbot inputs, performs routing, retrieval, grounding, and response generation.
    Returns the chatbot response, retrieved context string, grounding prompt, and tool execution logs.
    """
    if not message.strip():
        return "", history, "No message", "No message", "No tools run"
    
    # 1. Check MCP tool call simulation
    mcp_triggered, mcp_result = auto_detect_and_call_tools(message)
    
    if mcp_triggered:
        answer = mcp_result
        context_display = "N/A (Bypassed RAG due to MCP tool calling)"
        grounding_prompt = "N/A (Bypassed RAG due to MCP tool calling)"
    else:
        # 2. Retrieve contexts
        docs, metas = retrieve_context(message)
        contexts = list(zip(docs, metas))
        
        # Format context display for UI
        if not contexts:
            context_display = "🔍 No relevant documents retrieved from ChromaDB."
        else:
            context_display = ""
            for idx, (doc, meta) in enumerate(contexts):
                context_display += f"📦 **[Chunk {idx+1}] Source: {meta.get('source')} (Index {meta.get('chunk_index')})**\n"
                context_display += f"```text\n{doc}\n```\n\n"
        
        # 3. Grounding Prompt
        grounding_prompt = build_grounding_prompt(message, contexts)
        
        # 4. Generate Answer
        answer = generate_answer(grounding_prompt)
    
    # Update chat history
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    
    # Refresh tool logs
    tool_logs = get_tool_logs()
    
    return "", history, context_display, grounding_prompt, tool_logs

def upload_notes_handler(file_objects):
    """
    Handles files uploaded to the app, copies them to notes/ and ingests them into vector DB.
    """
    if not file_objects:
        return "No files uploaded."
    
    outputs = []
    for file_obj in file_objects:
        src_path = file_obj.name
        filename = os.path.basename(src_path)
        dest_path = os.path.join(NOTES_DIR, filename)
        
        try:
            # Copy to notes folder
            shutil.copy(src_path, dest_path)
            # Run ingestion pipeline through MCP
            res = ingest_file_via_mcp(filename)
            outputs.append(res)
        except Exception as e:
            outputs.append(f"Error copying/ingesting '{filename}': {str(e)}")
            
    # Return output logs and refresh chunks table
    return "\n".join(outputs), get_vector_db_dataframe()

def text_note_creation_handler(title, content):
    """
    Creates a new .txt note from text inputs and ingests it.
    """
    if not title.strip() or not content.strip():
        return "Error: Title and Content cannot be empty.", get_vector_db_dataframe()
    
    # Normalize title to a safe file name
    safe_title = "".join(c for c in title if c.isalnum() or c in (" ", "_", "-")).strip()
    safe_title = safe_title.replace(" ", "_") + ".txt"
    file_path = os.path.join(NOTES_DIR, safe_title)
    
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        res = ingest_file_via_mcp(safe_title)
        return f"File '{safe_title}' created successfully.\n{res}", get_vector_db_dataframe()
    except Exception as e:
        return f"Error creating file '{safe_title}': {str(e)}", get_vector_db_dataframe()

def get_vector_db_dataframe():
    """
    Queries ChromaDB and returns a DataFrame of its contents for UI display.
    """
    collection = get_chroma_collection()
    try:
        data = collection.get()
    except Exception as e:
        return pd.DataFrame([["Error querying ChromaDB", str(e), "", ""]], columns=["ID", "Source Note", "Chunk Index", "Content Snippet"])
        
    rows = []
    if data and data['ids']:
        for i in range(len(data['ids'])):
            cid = data['ids'][i]
            doc = data['documents'][i]
            meta = data['metadatas'][i] if data['metadatas'] else {}
            source = meta.get('source', 'Unknown')
            chunk_idx = meta.get('chunk_index', 'Unknown')
            snippet = doc[:150] + "..." if len(doc) > 150 else doc
            rows.append([cid, source, chunk_idx, snippet])
    
    if not rows:
        return pd.DataFrame([["No data", "No data", "No data", "Vector database is empty."]], columns=["ID", "Source Note", "Chunk Index", "Content Snippet"])
        
    return pd.DataFrame(rows, columns=["ID", "Source Note", "Chunk Index", "Content Snippet"])

def clear_vector_db_handler():
    """
    Clears all vectors in ChromaDB and returns logs.
    """
    collection = get_chroma_collection()
    try:
        count = collection.count()
        if count > 0:
            # ChromaDB delete all
            collection.delete(where={})
        return f"Successfully deleted all {count} records from ChromaDB.", get_vector_db_dataframe()
    except Exception as e:
        return f"Error clearing vector DB: {str(e)}", get_vector_db_dataframe()

def reindex_notes_handler():
    """
    Re-scans notes/ folder and re-ingests them.
    """
    logs = reindex_all_notes()
    return logs, get_vector_db_dataframe()

def update_settings(llm_mode, api_key, model_name, top_k, chunk_size, chunk_overlap):
    """
    Saves UI settings back into global AppConfig state.
    """
    AppConfig.LLM_MODE = llm_mode
    AppConfig.GEMINI_API_KEY = api_key
    AppConfig.LOCAL_MODEL_NAME = model_name
    AppConfig.RETRIEVAL_TOP_K = int(top_k)
    AppConfig.CHUNK_SIZE = int(chunk_size)
    AppConfig.CHUNK_OVERLAP = int(chunk_overlap)
    
    # If switching to Local LLM, load it lazily
    status_msg = f"Settings updated! Mode: {llm_mode} | Top-K: {top_k}"
    if llm_mode == "Local LLM":
        try:
            load_local_llm_pipeline()
            status_msg += " (Local model pipeline loaded successfully)"
        except Exception as e:
            status_msg += f" (Warning: failed to load local model: {e})"
            
    return status_msg

def run_mcp_tool_manually(tool_name, arguments_str):
    """
    Runs a tool directly from the dashboard for simulation.
    """
    import json
    try:
        if arguments_str.strip():
            # Parse arguments as a JSON list or dictionary
            args = json.loads(f"[{arguments_str}]")
            result = call_tool(tool_name, *args)
        else:
            result = call_tool(tool_name)
        return str(result), get_tool_logs()
    except Exception as e:
        return f"Error parsing arguments / executing tool: {str(e)}", get_tool_logs()

# --- Custom Styling CSS ---
custom_css = """
.container {
    max-width: 1200px;
    margin: 0 auto;
}
.header-box {
    text-align: center;
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    border: 1px solid rgba(139, 92, 246, 0.2);
    border-radius: 16px;
    padding: 30px;
    margin-bottom: 25px;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
}
.title-main {
    background: linear-gradient(90deg, #00f2fe 0%, #4facfe 50%, #8b5cf6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.8rem;
    font-weight: 850;
    margin: 0;
}
.subtitle-main {
    color: #94a3b8;
    font-size: 1.1rem;
    margin-top: 10px;
}
.custom-panel {
    border: 1px solid rgba(255, 255, 255, 0.08);
    background: rgba(15, 23, 42, 0.6);
    border-radius: 12px;
    padding: 15px;
    margin-bottom: 15px;
}
"""

# --- Build Gradio Interface ---

with gr.Blocks() as demo:
    
    with gr.Column(elem_classes="container"):
        # Header
        with gr.Column(elem_classes="header-box"):
            gr.Markdown("# 🌊 ScholarGPT", elem_classes="title-main")
            gr.Markdown("An End-to-End Grounded RAG Assistant using Local Notes, ChromaDB, and MCP Tool Simulation.", elem_classes="subtitle-main")
            
        with gr.Tabs():
            
            # --- TAB 1: CHAT ASSISTANT ---
            with gr.TabItem("💬 Chat Assistant"):
                with gr.Row():
                    # Left column: Chatbot
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(label="ScholarGPT Conversation", height=500)
                        msg = gr.Textbox(
                            placeholder="Ask ScholarGPT (e.g. 'What is RAG?', 'Add 25 and 10', 'Read mcp_specification.md')",
                            label="Your Message",
                            show_label=False,
                            autofocus=True
                        )
                        with gr.Row():
                            submit_btn = gr.Button("Send", variant="primary")
                            clear_btn = gr.Button("Clear Chat History")
                            
                    # Right column: RAG & MCP Pipeline Inspector
                    with gr.Column(scale=2):
                        gr.Markdown("### 🔍 Pipeline Inspector")
                        
                        with gr.Accordion("📄 Retrieved Context Chunks", open=True):
                            context_out = gr.Markdown("No queries run yet.", elem_classes="custom-panel")
                            
                        with gr.Accordion("⚙️ Grounded LLM Prompt", open=False):
                            prompt_out = gr.Textbox(
                                value="No queries run yet.", 
                                interactive=False, 
                                lines=10, 
                                max_lines=15, 
                                label="Prompt Template sent to LLM"
                            )
                            
                        with gr.Accordion("🔧 MCP Tool Call Log", open=True):
                            mcp_logs_out = gr.Code(
                                value="No tools run yet.", 
                                language="markdown",
                                interactive=False,
                                label="Simulated tool activities"
                            )
                            clear_mcp_btn = gr.Button("Clear Tool Logs", size="sm")

                # Wire chat actions
                chat_event = msg.submit(
                    chat_interface_fn, 
                    inputs=[msg, chatbot], 
                    outputs=[msg, chatbot, context_out, prompt_out, mcp_logs_out]
                )
                submit_btn.click(
                    chat_interface_fn, 
                    inputs=[msg, chatbot], 
                    outputs=[msg, chatbot, context_out, prompt_out, mcp_logs_out]
                )
                clear_btn.click(lambda: [], None, chatbot)
                clear_mcp_btn.click(lambda: (clear_tool_logs(), "No tools run yet.")[1], None, mcp_logs_out)

            # --- TAB 2: NOTES & INGESTION HUB ---
            with gr.TabItem("📁 Notes & Ingestion Hub"):
                gr.Markdown("### Ingestion Pipeline:\n**Local Notes Folder** ➔ **MCP-style File Access** ➔ **Text Chunking** ➔ **all-MiniLM-L6-v2 Embeddings** ➔ **ChromaDB**")
                
                with gr.Row():
                    # Left side: File Operations
                    with gr.Column(scale=1):
                        gr.Markdown("#### Ingest New Notes")
                        file_uploader = gr.File(
                            label="Upload Local Notes (.txt, .md, .pdf)",
                            file_count="multiple",
                            file_types=[".txt", ".md", ".pdf"]
                        )
                        upload_logs = gr.Textbox(label="Ingestion Output Logs", interactive=False, lines=4)
                        
                        gr.Markdown("#### Create Text Note Manually")
                        note_title = gr.Textbox(placeholder="ai_future.txt", label="Note Filename")
                        note_content = gr.Textbox(placeholder="Write details here...", label="Note Content", lines=5)
                        note_create_btn = gr.Button("Save & Ingest Note")
                        
                    # Right side: ChromaDB Inspector
                    with gr.Column(scale=2):
                        gr.Markdown("#### ChromaDB Vector Store Inspector")
                        db_table = gr.Dataframe(
                            value=get_vector_db_dataframe(),
                            headers=["ID", "Source Note", "Chunk Index", "Content Snippet"],
                            datatype=["str", "str", "str", "str"],
                            interactive=False,
                            wrap=True
                        )
                        
                        with gr.Row():
                            reindex_btn = gr.Button("🔄 Re-index All Notes Directory")
                            clear_db_btn = gr.Button("🗑️ Clear Vector Database", variant="stop")

                # Wire ingestion events
                file_uploader.upload(
                    upload_notes_handler, 
                    inputs=[file_uploader], 
                    outputs=[upload_logs, db_table]
                )
                note_create_btn.click(
                    text_note_creation_handler, 
                    inputs=[note_title, note_content], 
                    outputs=[upload_logs, db_table]
                ).then(lambda: ("", ""), None, [note_title, note_content]) # Clear inputs
                
                reindex_btn.click(
                    reindex_notes_handler,
                    outputs=[upload_logs, db_table]
                )
                clear_db_btn.click(
                    clear_vector_db_handler,
                    outputs=[upload_logs, db_table]
                )

            # --- TAB 3: MCP TOOLS DASHBOARD ---
            with gr.TabItem("🔧 MCP Tools Simulator"):
                gr.Markdown("### Model Context Protocol (MCP) Server Toolset\nView and interactively run simulated server-side tools.")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### Available Tools Schema")
                        for name, func in mcp_tools.items():
                            doc = func.__doc__.strip() if func.__doc__ else "No documentation."
                            gr.Markdown(f"🔹 **`{name}`**\n*{doc}*")
                            
                        gr.Markdown("#### Execute Tool Manually")
                        tool_dropdown = gr.Dropdown(choices=list(mcp_tools.keys()), label="Select Tool", value="calculator")
                        tool_args = gr.Textbox(
                            placeholder="e.g. 25, 10 for calculator or 'ai_overview.txt' for read_local_note",
                            label="Arguments (comma separated)"
                        )
                        run_tool_btn = gr.Button("Call Tool via MCP Client")
                        
                    with gr.Column(scale=2):
                        gr.Markdown("#### Manual Execution Output")
                        tool_exec_out = gr.Textbox(label="Execution Result", interactive=False, lines=3)
                        tool_history_out = gr.Code(label="MCP Tool Execution Logs History", language="markdown", lines=10)

                run_tool_btn.click(
                    run_mcp_tool_manually,
                    inputs=[tool_dropdown, tool_args],
                    outputs=[tool_exec_out, tool_history_out]
                )

            # --- TAB 4: SYSTEM SETTINGS ---
            with gr.TabItem("⚙️ Settings & Models"):
                gr.Markdown("### ScholarGPT Settings")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        llm_mode_sel = gr.Dropdown(
                            choices=["Mock", "Gemini API", "Local LLM"],
                            value=AppConfig.LLM_MODE,
                            label="LLM Generation Backend"
                        )
                        gemini_key_input = gr.Textbox(
                            value=AppConfig.GEMINI_API_KEY,
                            placeholder="Paste your Gemini API key here...",
                            label="Gemini API Key",
                            type="password"
                        )
                        hf_model_input = gr.Textbox(
                            value=AppConfig.LOCAL_MODEL_NAME,
                            label="Local HF Model Name (Loaded when Local LLM selected)"
                        )
                        
                    with gr.Column(scale=1):
                        top_k_slider = gr.Slider(
                            minimum=1, maximum=10, step=1,
                            value=AppConfig.RETRIEVAL_TOP_K,
                            label="Retrieval Top-K Chunks"
                        )
                        chunk_size_slider = gr.Slider(
                            minimum=100, maximum=2000, step=50,
                            value=AppConfig.CHUNK_SIZE,
                            label="Document Chunk Size (characters)"
                        )
                        chunk_overlap_slider = gr.Slider(
                            minimum=0, maximum=500, step=10,
                            value=AppConfig.CHUNK_OVERLAP,
                            label="Document Chunk Overlap (characters)"
                        )
                
                settings_save_btn = gr.Button("Apply & Save Settings", variant="primary")
                settings_status = gr.Textbox(label="Settings Status", interactive=False)
                
                settings_save_btn.click(
                    update_settings,
                    inputs=[llm_mode_sel, gemini_key_input, hf_model_input, top_k_slider, chunk_size_slider, chunk_overlap_slider],
                    outputs=[settings_status]
                )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Soft(primary_hue="cyan", neutral_hue="slate"), css=custom_css)
