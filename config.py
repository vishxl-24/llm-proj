import os

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NOTES_DIR = os.path.join(BASE_DIR, "notes")
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chromadb_storage")

# Ensure directories exist
os.makedirs(NOTES_DIR, exist_ok=True)
os.makedirs(CHROMA_DB_DIR, exist_ok=True)

# Load .env manually if exists
env_path = os.path.join(BASE_DIR, ".env")
if os.path.exists(env_path):
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    os.environ[key.strip()] = val.strip().strip("'\"")
    except Exception:
        pass

# Check for environmental API key
api_key = os.getenv("api_key_gemini", "")

# Configuration settings with defaults
class AppConfig:
    LLM_MODE = "Gemini API" if api_key else "Mock"  # Automatically switch to Gemini API if key is present
    GEMINI_API_KEY = api_key
    RETRIEVAL_TOP_K = 3             # Number of context chunks to fetch
    CHUNK_SIZE = 500                # Chunk size for document splitting
    CHUNK_OVERLAP = 50              # Overlap between chunks
    LOCAL_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"  # Lightweight offline model
