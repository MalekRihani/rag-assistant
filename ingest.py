"""Index the documents of DATA_DIR (PDF, TXT, MD) into a ChromaDB vector store."""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHROMA_DIR, COLLECTION, DATA_DIR, get_embeddings


def load_documents(data_dir: str):
    docs = []
    for path in sorted(Path(data_dir).rglob("*")):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
        elif suffix in {".txt", ".md"}:
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
    return docs


def main():
    docs = load_documents(DATA_DIR)
    if not docs:
        raise SystemExit(f"No documents found in '{DATA_DIR}/'")
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    Chroma.from_documents(
        chunks,
        get_embeddings(),
        collection_name=COLLECTION,
        persist_directory=CHROMA_DIR,
    )
    print(f"Indexed {len(docs)} pages -> {len(chunks)} chunks in '{CHROMA_DIR}/'")


if __name__ == "__main__":
    main()
