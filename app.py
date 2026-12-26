"""Streamlit chat app for the Gen Z Protests Q&A.

Run from the project folder:

    conda activate QA
    streamlit run app.py
"""

import os
from collections import Counter
from pathlib import Path

import streamlit as st

from langchain_core.chat_history import InMemoryChatMessageHistory

from agents import SOURCES, GenZQAAgents
from rag_chain import build_chat_rag_chain, doc_label
from chunking import DEFAULT_STRATEGY, STRATEGIES, chunk_label
from vector_store import get_embeddings, index_folder, load_vector_store, source_filter

ROOT = Path(__file__).parent
DOCS_DIR = ROOT / "data" / "genz_docs"
DB_DIR = ROOT / "chroma_db"
FAST, AGENTS, SEARCH = "Fast (1 Gemini call)", "Agents (Gemini)", "Search only (no LLM)"
SOURCE_LABELS = {"documents": "Documents (your files)", "wikipedia": "Wikipedia", "web": "Web search"}

st.set_page_config(page_title="Gen Z Protests Q&A", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding model…")
def embeddings():
    return get_embeddings()


@st.cache_resource(show_spinner="Loading the vector store…")
def get_store(strategy: str = DEFAULT_STRATEGY):
    """Open the Chroma collection for one chunking strategy (once per server) and bring it up to date
    with the documents folder. Each strategy has its own collection, so switching needs no re-indexing."""
    store = load_vector_store(embeddings(), persist_directory=DB_DIR, strategy=strategy)
    index_folder(store, DOCS_DIR, verbose=False, strategy=strategy)  # fast when nothing changed
    return store


def chunk_counts(store) -> Counter:
    return Counter(m["file_type"] for m in store.get(include=["metadatas"])["metadatas"] if m)


def source_label(metadata: dict) -> str:
    return chunk_label(metadata)


def get_history(_session_id: str = "") -> InMemoryChatMessageHistory:
    """This browser session's ChatMessageHistory: the questions and written answers (no sources list)
    that every mode uses for follow-ups. Search-only results and errors are not added to it."""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = InMemoryChatMessageHistory()
    return st.session_state.chat_history


def history_as_dicts() -> list[dict]:
    """The ChatMessageHistory as [{"role": "user" | "assistant", "content"}] for the agents."""
    return [{"role": "user" if m.type == "human" else "assistant", "content": m.content}
            for m in get_history().messages]


def search_with_history(store, question: str, previous: str | None, k: int, where: dict | None):
    """Search-only mode, chat-style without an LLM: also search for the previous question plus this one,
    so follow-ups like "and in Kenya?" find the right topic, and keep the best k passages."""
    queries = [question] + ([f"{previous} {question}"] if previous else [])
    best = {}
    for query in queries:
        for doc, score in store.similarity_search_with_relevance_scores(query, k=k, filter=where):
            key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content[:200])
            if key not in best or score > best[key][1]:
                best[key] = (doc, score)
    return sorted(best.values(), key=lambda pair: -pair[1])[:k], queries


has_key = bool(os.getenv("GOOGLE_API_KEY"))  # agents.py loads .env on import

# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Mode",
        [FAST, AGENTS, SEARCH],
        index=0 if has_key else 2,
        help="Fast: one search of the vector store, then one Gemini call (a few seconds). "
             "Agents: Gemini plans several searches, incl. live Wikipedia/web (slower, 1-5 min). "
             "Search only: the closest passages, no LLM, no API key needed.",
    )
    strategy = st.segmented_control(
        "Chunking", list(STRATEGIES), default=DEFAULT_STRATEGY, format_func=lambda s: STRATEGIES[s],
        help="By size: pieces of about 1000 characters. "
             "By document structure: whole paragraphs kept under their heading.",
    ) or DEFAULT_STRATEGY  # clicking the selected option again clears it
    store = get_store(strategy)
    st.subheader("Sources")
    sources = [s for s in SOURCES if st.checkbox(SOURCE_LABELS[s], value=True, key=f"src_{s}")]
    k = st.slider("Passages to use (fast / search only)", 1, 10, 6)
    show_steps = st.toggle("Show agent steps", value=True)

    counts = chunk_counts(store)
    st.caption("Vector store: " + ", ".join(f"{n} {t}" for t, n in sorted(counts.items()))
               + f" ({sum(counts.values())} chunks)")
    if not has_key:
        st.warning("No GOOGLE_API_KEY found in .env, so Fast and Agents are off. Search only still works.")
    if st.button("Clear chat"):
        st.session_state.messages = []
        get_history().clear()

# ---------- chat ----------
st.title("📚 Gen Z Protests Q&A")
st.caption("Ask about the Gen Z protests and youth uprisings (Nepal 2025, Kenya, Bangladesh, Madagascar, "
           "Morocco, Indonesia…). Follow-up questions work: every mode uses the last 3 questions and answers. "
           "Use *Clear chat* to start a new topic.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("steps") and show_steps:
            with st.expander(f"Agent steps ({len(msg['steps'])})"):
                st.code("\n".join(msg["steps"]), language=None)

question = st.chat_input("e.g. How many students were killed in the Nepal Gen Z protests?")
if question:
    previous_question = next((m["content"] for m in reversed(st.session_state.messages) if m["role"] == "user"), None)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        steps: list[str] = []
        if not sources:
            answer = "Select at least one source in the sidebar."
            st.warning(answer)

        elif mode == SEARCH:
            # Same filter as the agents: leave out Wikipedia/web chunks when that source is unticked.
            results, queries = search_with_history(store, question, previous_question, k, source_filter(sources))
            if len(queries) > 1:
                st.caption(f"Also searched for: *{queries[1]}*")
            if not results:
                answer = "No passages found."
            else:
                parts = [f"**{i}. {source_label(d.metadata)}** (score {score:.2f})"
                         + (f" [link]({d.metadata['url']})" if d.metadata.get("url") else "")
                         + "\n\n> " + " ".join(d.page_content.split())[:700] + "…"
                         for i, (d, score) in enumerate(results, 1)]
                answer = "\n\n".join(parts)
            st.markdown(answer)

        elif not has_key:
            answer = "Gemini needs a GOOGLE_API_KEY in `.env`. Switch to *Search only* in the sidebar, or add the key."
            st.error(answer)

        elif mode == FAST:
            try:
                with st.spinner("Searching and asking Gemini…"):
                    # RunnableWithMessageHistory loads get_history() into the prompt, then saves this Q&A to it.
                    result = build_chat_rag_chain(store, k=k, sources=sources, get_history=get_history).invoke(
                        {"question": question}, config={"configurable": {"session_id": "streamlit"}})
                notes = []
                if len(get_history().messages) > 2:  # this Q&A was just saved; was there history before it?
                    notes.append("used chat history" if result["used_history"] else "chat history not needed")
                if result["search_query"] != question:
                    notes.append(f"searched for: *{result['search_query']}*")
                if notes:
                    text = " · ".join(notes)
                    st.caption(text[0].upper() + text[1:])
                answer = result["answer"] + "\n\n**Sources**\n" + "\n".join(
                    f"{i}. {doc_label(d)}" for i, d in enumerate(result["docs"], 1))
            except Exception as e:  # every model busy, quota, invalid key…
                answer = (f"Fast mode failed: `{e.__class__.__name__}: {str(e)[:300]}`\n\n"
                          "If this is a quota error (429), wait and try again, or use *Search only*.")
            st.markdown(answer)

        else:
            had_history, used_history = bool(get_history().messages), None
            with st.status("Agents are working…", expanded=show_steps) as status:
                def log(line: str) -> None:
                    steps.append(line)
                    if show_steps:
                        status.write(f"`{line}`")

                try:
                    agents = GenZQAAgents(store, sources=sources, verbose=True, log=log)
                    answer = agents.ask(question, chat_history=history_as_dicts())
                    used_history = agents.used_history
                    get_history().add_user_message(question)
                    get_history().add_ai_message(answer)
                    status.update(label=f"Done ({len(steps)} steps)", state="complete", expanded=False)
                except Exception as e:  # quota exhausted, every model busy, invalid key…
                    answer = (f"The agents failed: `{e.__class__.__name__}: {str(e)[:300]}`\n\n"
                              "If this is a quota error (429), wait and try again, or use *Search only*.")
                    status.update(label="Failed", state="error", expanded=True)
            if had_history and used_history is not None:
                st.caption("Supervisor read the chat history" if used_history
                           else "Supervisor didn't need the chat history")
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer, "steps": steps})
