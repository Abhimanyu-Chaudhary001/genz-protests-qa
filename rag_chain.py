"""Fast mode: a chat-based RAG chain built from LangChain runnables.

    question + chat history
        ─► rewrite follow-up into a standalone question (Gemini, only when there is history)
        ─► retriever (Chroma, top k chunks)
        ─► chat prompt (system + passages, earlier messages, new question)
        ─► Gemini ─► answer

Unlike the agents (agents.py), nothing decides what to search: the (rewritten) question is the
search query, the closest chunks are pasted into the prompt, and Gemini answers once. Much faster
and cheaper, but it can't search again or look things up on Wikipedia/the web live; it only sees
the chunks already in the vector store.

Easiest: let a ChatMessageHistory remember the conversation (one history per session_id):

    chat = build_chat_rag_chain(vector_store)
    config = {"configurable": {"session_id": "me"}}
    chat.invoke({"question": "How many students were killed in Nepal?"}, config=config)
    follow = chat.invoke({"question": "And who was blamed?"}, config=config)   # remembers the first
    follow["search_query"], follow["answer"], follow["docs"]

Or pass the history yourself with build_rag_chain:

    chain = build_rag_chain(vector_store)
    chain.invoke({"question": "And who was blamed?", "chat_history": [HumanMessage(...), AIMessage(...)]})
"""

from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda, RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI

from agents import MODELS, SOURCES  # same Gemini models (tried in order) and source names as the agents
from vector_store import source_filter

load_dotenv(Path(__file__).with_name(".env"))

MAX_HISTORY_MESSAGES = 6  # last 3 question/answer pairs are sent to Gemini (only when needed)

# Asked before a follow-up, with only the previous and the new question (not the long answers), so the
# chat history is sent only when the new question depends on it. Fast mode only (in Agents mode the supervisor decides itself).
HISTORY_CHECK_PROMPT = """Decide whether the NEW question can only be understood with the earlier \
conversation.

Answer YES if it refers back to it: words like "it", "they", "them", "that", "there", "he", "she"; \
"what about…", "and in…", "why?"; a missing subject that the previous question supplies (for example \
"How many died?" after a question about Nepal); or asking to explain, compare or expand an earlier answer.
Answer NO if it is complete on its own, or starts a new topic.

Previous question: {previous}
NEW question: {question}

Reply with only YES or NO."""


def parse_yes_no(text: str) -> bool:
    """True for a YES reply. Anything unclear counts as YES, so a real follow-up never loses its context."""
    return not (text or "").strip().upper().startswith("NO")


# Before a follow-up: one short call with just the previous and new question decides if history is needed.
HISTORY_CHECK = ChatPromptTemplate.from_messages([("human", HISTORY_CHECK_PROMPT)])

# Turns a follow-up ("and in Kenya?") into a question that makes sense on its own, for the search.
CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's last question so it can be understood without the conversation, for a "
     "search engine. Fill in what words like 'it', 'they', 'there' or 'that' refer to. If it is "
     "already clear on its own, return it unchanged. Return only the question."),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about the Gen Z protests and youth-led uprisings using ONLY the numbered "
     "passages below.\n"
     "- Cite passages like [1] or [2][3] after each fact.\n"
     "- If passages give different figures (e.g. death tolls), give each one with its source.\n"
     "- If the passages don't contain the answer, say so plainly; don't guess or use outside knowledge.\n"
     "- Keep it short and clear.\n"
     "- Earlier messages are there to understand follow-up questions; facts must still come from the "
     "passages.\n\n"
     "Passages:\n{context}"),
    MessagesPlaceholder("chat_history", optional=True),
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


def _as_input(x: str | dict) -> dict:
    """Accept a plain question or {"question", "chat_history"}; keep only the recent history."""
    if isinstance(x, str):
        x = {"question": x}
    history: list[BaseMessage] = list(x.get("chat_history") or [])[-MAX_HISTORY_MESSAGES:]
    return {"question": x["question"], "chat_history": history}


def build_rag_chain(vector_store: Chroma, k: int = 6, sources=SOURCES, llm: Runnable | None = None) -> Runnable:
    """Chat RAG chain. invoke(question or {"question", "chat_history"}) returns
    {"question", "chat_history", "used_history", "search_query", "docs", "answer"}.

    With history, a short check decides first whether the question needs it; if not, the history is
    dropped and the question is answered on its own (no rewrite call, smaller prompt)."""
    unknown = set(sources) - set(SOURCES)
    if unknown or not sources:
        raise ValueError(f"sources must be a non-empty subset of {SOURCES}, got {list(sources)}")

    llm = llm or get_llm()
    retriever = vector_store.as_retriever(search_kwargs={"k": k, "filter": source_filter(list(sources))})

    def previous_question(x: dict) -> str:
        return next((m.content for m in reversed(x["chat_history"]) if m.type == "human"), "")

    # Does the question need the history? No history: nothing to check (no Gemini call).
    used_history = RunnableBranch(
        (lambda x: not x["chat_history"], lambda x: False),
        RunnablePassthrough.assign(previous=previous_question) | HISTORY_CHECK | llm | StrOutputParser()
        | parse_yes_no,
    ).with_fallbacks([RunnableLambda(lambda x: bool(x["chat_history"]))])  # check failed: keep history

    def drop_unneeded_history(x: dict) -> dict:
        return x if x["used_history"] else {**x, "chat_history": []}

    # No history (or not needed): search with the question as asked (no extra Gemini call).
    search_query = RunnableBranch(
        (lambda x: not x["chat_history"], lambda x: x["question"]),
        CONDENSE_PROMPT | llm | StrOutputParser() | str.strip,
    )
    answer = (
        RunnablePassthrough.assign(context=lambda x: format_docs(x["docs"]))
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return (
        RunnableLambda(_as_input)
        | RunnablePassthrough.assign(used_history=used_history)
        | RunnableLambda(drop_unneeded_history)
        | RunnablePassthrough.assign(search_query=search_query)
        | RunnablePassthrough.assign(docs=(lambda x: x["search_query"]) | retriever)
        | RunnablePassthrough.assign(answer=answer)
    ).with_config(run_name="fast_rag_chain")  # the name shown in LangSmith


# One ChatMessageHistory per session_id. (InMemoryChatMessageHistory is the current name of LangChain's
# ChatMessageHistory class; the old import from langchain_community is an alias of it.)
_histories: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """The chat history for a session, created on first use. Kept in memory until the program exits."""
    return _histories.setdefault(session_id, InMemoryChatMessageHistory())


def build_chat_rag_chain(vector_store: Chroma, k: int = 6, sources=SOURCES, llm: Runnable | None = None,
                         get_history: Callable[[str], BaseChatMessageHistory] = get_session_history,
                         ) -> RunnableWithMessageHistory:
    """build_rag_chain wrapped in RunnableWithMessageHistory: it loads the session's ChatMessageHistory
    into "chat_history" before each call, and saves the question and answer to it afterwards.

    invoke({"question": ...}, config={"configurable": {"session_id": ...}})
    get_history(session_id) must return a BaseChatMessageHistory (default: in-memory, per session_id).
    """
    return RunnableWithMessageHistory(
        build_rag_chain(vector_store, k=k, sources=sources, llm=llm),
        get_history,
        input_messages_key="question",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )


if __name__ == "__main__":
    import sys
    import time

    from vector_store import get_embeddings, load_vector_store

    # Interactive chat in the terminal: follow-up questions remember the earlier answers.
    store = load_vector_store(get_embeddings(), persist_directory=Path(__file__).with_name("chroma_db"))
    chat = build_chat_rag_chain(store)
    config = {"configurable": {"session_id": "terminal"}}
    first = " ".join(sys.argv[1:])
    print("Ask about the Gen Z protests (empty line to quit).")
    while question := (first or input("\nYou: ").strip()):
        first = ""
        start = time.time()
        result = chat.invoke({"question": question}, config=config)  # the history is loaded and saved for us
        if len(get_session_history("terminal").messages) > 2:  # was there history before this Q&A?
            print(f"(chat history needed: {'yes' if result['used_history'] else 'no'})")
        if result["search_query"] != question:
            print(f"(searched for: {result['search_query']})")
        print(f"\n{result['answer']}\n\nSources:")
        for i, d in enumerate(result["docs"], 1):
            print(f"  [{i}] {doc_label(d)}")
        print(f"({time.time() - start:.1f} s, {len(get_session_history('terminal').messages)} messages in history)")
