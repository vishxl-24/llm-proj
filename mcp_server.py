import os
import re
from config import NOTES_DIR
from pdf_parser import extract_pdf_text

# In-memory execution logs for UI display
tool_execution_logs = []

def get_tool_logs():
    """
    Returns a formatted string of recent tool execution logs.
    """
    if not tool_execution_logs:
        return "No tools executed yet."
    
    logs = []
    for i, log in enumerate(tool_execution_logs):
        logs.append(f"[{i+1}] Tool: {log['tool']}\n    Args: {log['args']}\n    Result: {log['result']}\n" + "-"*40)
    return "\n".join(logs)

def clear_tool_logs():
    global tool_execution_logs
    tool_execution_logs = []

# --- Tool Definitions ---

def calculator(a, b):
    """
    Perform addition of two numbers.
    """
    try:
        val_a = float(a)
        val_b = float(b)
        # Check if they are integers to output clean numbers
        if val_a.is_integer() and val_b.is_integer():
            return int(val_a + val_b)
        return val_a + val_b
    except ValueError:
        return f"Error: Invalid numbers '{a}' or '{b}'"

def get_student_data():
    """
    Fetch student database profile record.
    """
    return {
        "student_id": "STU2026_09A",
        "name": "Suraj",
        "course": "Agentic AI & Advanced RAG Systems",
        "grade": "A+",
        "status": "Enrolled",
        "joined_date": "2026-01-15"
    }

def read_local_note(filename):
    """
    Read the contents of a local file in the notes directory.
    Supports txt, md, and pdf.
    """
    # Safe path checking to prevent path traversal
    safe_name = os.path.basename(filename)
    file_path = os.path.join(NOTES_DIR, safe_name)
    
    if not os.path.exists(file_path):
        return f"Error: Note file '{safe_name}' not found."
    
    if safe_name.lower().endswith(".pdf"):
        return extract_pdf_text(file_path)
    
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Error reading note: {str(e)}"

def list_local_notes():
    """
    List files available in the notes directory.
    """
    try:
        files = os.listdir(NOTES_DIR)
        return [f for f in files if os.path.isfile(os.path.join(NOTES_DIR, f))]
    except Exception as e:
        return f"Error listing notes directory: {str(e)}"

# --- MCP Tool Map ---

mcp_tools = {
    "calculator": calculator,
    "get_student_data": get_student_data,
    "read_local_note": read_local_note,
    "list_local_notes": list_local_notes
}

def call_tool(tool_name, *args):
    """
    Simulated MCP client interface to call a registered tool.
    """
    if tool_name not in mcp_tools:
        result = f"Error: Tool '{tool_name}' not found."
        tool_execution_logs.append({
            "tool": tool_name,
            "args": args,
            "result": result
        })
        return result
    
    try:
        tool_func = mcp_tools[tool_name]
        result = tool_func(*args)
        tool_execution_logs.append({
            "tool": tool_name,
            "args": args,
            "result": result
        })
        return result
    except Exception as e:
        result = f"Error executing tool: {str(e)}"
        tool_execution_logs.append({
            "tool": tool_name,
            "args": args,
            "result": result
        })
        return result

def auto_detect_and_call_tools(user_query):
    """
    Simple rule-based routing to detect if the query refers to a specific tool.
    If a tool is detected, it executes it and returns (True, ToolOutput).
    Otherwise, returns (False, None).
    """
    query_lower = user_query.lower()
    
    # 1. Calculator Check
    calc_match = re.search(r'(?:calculator|add|plus|sum)\b.*?(\d+(?:\.\d+)?)\s*(?:and|\+|,)?\s*(\d+(?:\.\d+)?)', query_lower)
    if calc_match:
        a, b = calc_match.group(1), calc_match.group(2)
        res = call_tool("calculator", a, b)
        return True, f"[MCP Tool Call: calculator({a}, {b})] --> Result: {res}"
        
    # 2. Student Data Check
    if "student data" in query_lower or "student record" in query_lower or "about suraj" in query_lower:
        res = call_tool("get_student_data")
        return True, f"[MCP Tool Call: get_student_data()] --> Result: {res}"
        
    # 3. List Local Notes
    if "list notes" in query_lower or "show files" in query_lower or "list local notes" in query_lower:
        res = call_tool("list_local_notes")
        return True, f"[MCP Tool Call: list_local_notes()] --> Result: {res}"
        
    return False, None
