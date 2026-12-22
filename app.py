"""Streamlit chat app for the Gen Z Protests Q&A.

Run from the project folder:

    conda activate QA
    streamlit run app.py
"""

import os
from collections import Counter
from pathlib import Path

import streamlit as st

from agents import SOURCES, GenZQAAgents
from rag_chain import build_rag_chain, doc_label
from vector_store import get_embeddings, index_folder, load_vector_store, source_filter

ROOT = Path(__file__).parent
DOCS_DIR = ROOT / "data" / "genz_docs"
DB_DIR = ROOT / "chroma_db"
FAST, AGENTS, SEARCH = "Fast (1 Gemini call)", "Agents (Gemini)", "Search only (no LLM)"
SOURCE_LABELS = {"documents": "Documents (your files)", "wikipedia": "Wikipedia", "web": "Web search"}

st.set_page_config(page_title="Gen Z Protests Q&A", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding model and vector store…")
def get_store():
    """Open the Chroma store once per server and bring it up to date with the documents folder."""
    store = load_vector_store(get_embeddings(), persist_directory=DB_DIR)
    index_folder(store, DOCS_DIR, verbose=False)  # fast when nothing changed
    return store


def chunk_counts(store) -> Counter:
    return Counter(m["file_type"] for m in store.get(include=["metadatas"])["metadatas"] if m)


def source_label(metadata: dict) -> str:
    label = metadata.get("source", "unknown")
    if "page" in metadata:
        label += f", page {metadata['page']}"
    return label


store = get_store()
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

# ---------- chat ----------
st.title("📚 Gen Z Protests Q&A")
st.caption("Ask about the Gen Z protests and youth uprisings (Nepal 2025, Kenya, Bangladesh, Madagascar, "
           "Morocco, Indonesia…). Each question is answered on its own; earlier messages aren't used as context.")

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
            results = store.similarity_search_with_relevance_scores(question, k=k, filter=source_filter(sources))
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
                    result = build_rag_chain(store, k=k, sources=sources).invoke(question)
                answer = result["answer"] + "\n\n**Sources**\n" + "\n".join(
                    f"{i}. {doc_label(d)}" for i, d in enumerate(result["docs"], 1))
            except Exception as e:  # every model busy, quota, invalid key…
                answer = (f"Fast mode failed: `{e.__class__.__name__}: {str(e)[:300]}`\n\n"
                          "If this is a quota error (429), wait and try again, or use *Search only*.")
            st.markdown(answer)

        else:
            with st.status("Agents are working…", expanded=show_steps) as status:
                def log(line: str) -> None:
                    steps.append(line)
                    if show_steps:
                        status.write(f"`{line}`")

                try:
                    agents = GenZQAAgents(store, sources=sources, verbose=True, log=log)
                    answer = agents.ask(question)
                    status.update(label=f"Done ({len(steps)} steps)", state="complete", expanded=False)
                except Exception as e:  # quota exhausted, every model busy, invalid key…
                    answer = (f"The agents failed: `{e.__class__.__name__}: {str(e)[:300]}`\n\n"
                              "If this is a quota error (429), wait and try again, or use *Search only*.")
                    status.update(label="Failed", state="error", expanded=True)
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer, "steps": steps})
