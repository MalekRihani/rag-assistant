import os

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

DATA_DIR = os.getenv("DATA_DIR", "data")
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
COLLECTION = "documents"
EMBED_MODEL = os.getenv(
    "EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


def get_embeddings():
    """Multilingual sentence-transformers embeddings (French + English)."""
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_llm():
    """Any OpenAI-compatible LLM: Llama via Ollama (default) or GPT via OpenAI."""
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "llama3.1"),
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.getenv("LLM_API_KEY", "ollama"),
        temperature=0,
    )
