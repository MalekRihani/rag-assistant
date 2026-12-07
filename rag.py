"""RAG pipeline orchestrated with LangGraph: retrieve -> generate."""
from typing import TypedDict

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from config import CHROMA_DIR, COLLECTION, get_embeddings, get_llm

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer only from the context below. If the answer is not in the "
            "context, say you don't know. Cite your sources as [1], [2]... "
            "Answer in the language of the question.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


class State(TypedDict):
    question: str
    documents: list[Document]
    answer: str


def build_graph(k: int = 4):
    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )
    retriever = store.as_retriever(search_kwargs={"k": k})
    chain = PROMPT | get_llm()

    def retrieve(state: State):
        return {"documents": retriever.invoke(state["question"])}

    def generate(state: State):
        context = "\n\n".join(
            f"[{i + 1}] {d.page_content}" for i, d in enumerate(state["documents"])
        )
        answer = chain.invoke({"context": context, "question": state["question"]})
        return {"answer": answer.content}

    graph = StateGraph(State)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()
