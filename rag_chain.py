"""Fast mode: a plain RAG chain built from LangChain runnables.

    question ─► retriever (Chroma, top k chunks) ─► prompt ─► Gemini (1 call) ─► answer

Unlike the agents (agents.py), nothing decides what to search: the question is used as the search
query, the closest chunks are pasted into the prompt, and Gemini answers once. Much faster and
cheaper, but it can't search again or look things up on Wikipedia/the web live; it only sees the
chunks already in the vector store.

    chain = build_rag_chain(vector_store)
    result = chain.invoke("How many students were killed?")
    result["answer"], result["docs"]
"""

from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI

from agents import MODELS, SOURCES  # same Gemini models (tried in order) and source names as the agents
from vector_store import source_filter

load_dotenv(Path(__file__).with_name(".env"))

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about the Gen Z protests and youth-led uprisings using ONLY the numbered "
     "passages below.\n"
     "- Cite passages like [1] or [2][3] after each fact.\n"
     "- If passages give different figures (e.g. death tolls), give each one with its source.\n"
     "- If the passages don't contain the answer, say so plainly; don't guess or use outside knowledge.\n"
     "- Keep it short and clear.\n\n"
     "Passages:\n{context}"),
    ("human", "{question}"),
])


def doc_label(doc: Document) -> str:
    """Source label for a chunk, e.g. 'amnesty.pdf, page 4' or 'Wikipedia: ... (url)'."""
    m = doc.metadata
    label = m.get("source", "unknown")
    if "page" in m:
        label += f", page {m['page']}"
    if m.get("url") and m["url"] != m.get("source"):
        label += f" ({m['url']})"
    return label


def format_docs(docs: list[Document]) -> str:
    """Numbered passages for the prompt: [1] source\\ntext."""
    return "\n\n".join(f"[{i}] {doc_label(d)}\n{d.page_content}" for i, d in enumerate(docs, 1))


def get_llm(models: list[str] = MODELS, temperature: float = 0.2) -> Runnable:
    """Gemini chat model that falls back to the next model on errors (busy, quota…)."""
    llms = [ChatGoogleGenerativeAI(model=m, temperature=temperature, max_retries=1, timeout=60)
            for m in models]
    return llms[0].with_fallbacks(llms[1:]) if len(llms) > 1 else llms[0]


def build_rag_chain(vector_store: Chroma, k: int = 6, sources=SOURCES, llm: Runnable | None = None) -> Runnable:
    """Retriever → prompt → Gemini → text. invoke(question) returns {"question", "docs", "answer"}."""
    unknown = set(sources) - set(SOURCES)
    if unknown or not sources:
        raise ValueError(f"sources must be a non-empty subset of {SOURCES}, got {list(sources)}")

    retriever = vector_store.as_retriever(search_kwargs={"k": k, "filter": source_filter(list(sources))})
    answer = (
        {"context": lambda x: format_docs(x["docs"]), "question": lambda x: x["question"]}
        | RAG_PROMPT
        | (llm or get_llm())
        | StrOutputParser()
    )
    return RunnableParallel(docs=retriever, question=RunnablePassthrough()).assign(answer=answer)


if __name__ == "__main__":
    import sys
    import time

    from vector_store import get_embeddings, load_vector_store

    question = " ".join(sys.argv[1:]) or "How many students were killed in the Nepal Gen Z protests?"
    store = load_vector_store(get_embeddings(), persist_directory=Path(__file__).with_name("chroma_db"))
    start = time.time()
    result = build_rag_chain(store).invoke(question)
    print(f"Q: {question}\n\n{result['answer']}\n\nSources:")
    for i, d in enumerate(result["docs"], 1):
        print(f"  [{i}] {doc_label(d)}")
    print(f"\n({time.time() - start:.1f} s)")
