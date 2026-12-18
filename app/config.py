import os
from dotenv import load_dotenv

load_dotenv(override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.1-flash-lite").strip().strip('"').strip("'")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db").strip()
SQLITE_PATH = os.getenv("SQLITE_PATH", "./chat.db").strip()
