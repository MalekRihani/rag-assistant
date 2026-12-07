"""FastAPI service exposing the RAG assistant."""
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel

from rag import build_graph

app = FastAPI(title="RAG Document Assistant")


class Question(BaseModel):
    question: str
    k: int = 4


class Source(BaseModel):
    id: int
    source: str
    page: int | None = None


class Answer(BaseModel):
    answer: str
    sources: list[Source]


@lru_cache
def get_graph(k: int):
    return build_graph(k)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=Answer)
def ask(q: Question):
    result = get_graph(q.k).invoke({"question": q.question})
    sources = [
        Source(
            id=i + 1,
            source=str(d.metadata.get("source", "")),
            page=d.metadata.get("page"),
        )
        for i, d in enumerate(result["documents"])
    ]
    return Answer(answer=result["answer"], sources=sources)
