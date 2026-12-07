# RAG Document Assistant

A Retrieval-Augmented Generation (RAG) assistant that answers questions about your own documents (PDF, TXT, Markdown), with cited sources.

**Stack:** Python · LangChain · LangGraph · ChromaDB · Sentence-Transformers · LLM (Llama via Ollama, or GPT) · FastAPI · Docker

## How it works

1. **Ingestion** (`ingest.py`): documents are loaded, split into overlapping chunks (800 / 120 characters), embedded with a multilingual Sentence-Transformers model, and stored in a ChromaDB vector store.
2. **Retrieval + generation** (`rag.py`): a LangGraph graph `retrieve → generate` fetches the top-k most similar chunks and asks the LLM to answer *only* from that context, citing sources like `[1]`.
3. **API** (`main.py`): FastAPI exposes `POST /ask`, returning the answer and its sources (file and page).

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env            # choose Llama (Ollama) or GPT
ollama pull llama3.1            # if you use Ollama
mkdir data   # then put your PDF / TXT / MD documents in data/
python ingest.py
uvicorn main:app --reload
```

Then open http://localhost:8000/docs, or:

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What is this document about?"}'
```

### Docker

```bash
docker build -t rag-assistant .
docker run -p 8000:8000 --env-file .env -v $(pwd)/chroma_db:/app/chroma_db rag-assistant
```

## Possible improvements
- Hybrid search (BM25 + vectors) and re-ranking
- Evaluation of answers (faithfulness, relevance) with RAGAS
- Conversation memory and a simple web UI
