"""Chroma vector store: open it, and load a folder of files into it with LangChain's
DirectoryLoader + the `unstructured` package.

index_folder() goes through the folder's files and brings the store up to date: new files are
added, changed files have their old chunks replaced, unchanged files are skipped (every chunk
records a hash of its file's contents), and with remove_missing=True files deleted from the
folder are removed from the store too.

There is one Chroma collection per chunking strategy (see chunking.py), so both can be searched
and compared without rebuilding:

    "size"       -> collection "genz_docs"            fixed ~1000-character chunks
    "hierarchy"  -> collection "genz_docs_hierarchy"  chunks that follow headings and paragraphs

Build or update both from the terminal:  python vector_store.py --strategy both --online
"""

import hashlib
import logging
import os
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("UNSTRUCTURED_DISABLE_NOTICE", "1")  # hide unstructured's advert

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from chunking import DEFAULT_STRATEGY, STRATEGIES, check_strategy, chunk_label, split, split_elements
from document_loader import (GENZ_WEB_QUERIES, GENZ_WIKI_TITLES, load_web_search, load_wikipedia,
                             split_documents)

DEFAULT_DIR = "chroma_db"
DEFAULT_COLLECTION = "genz_docs"
COLLECTIONS = {"size": DEFAULT_COLLECTION, "hierarchy": "genz_docs_hierarchy"}  # one per strategy
FILE_TYPES = ("pdf", "txt", "docx")
# "fast": read the PDF's text layer directly (no OCR; all PDFs here have one).
# "paged" mode (size strategy): one Document per PDF page (with its page number), one per TXT/DOCX file.
# "elements" mode (hierarchy strategy): one Document per heading, paragraph, list item... with its
# category ("Title", "NarrativeText", ...) and page number, so the structure can be followed.
UNSTRUCTURED_KWARGS = {"mode": "paged", "strategy": "fast"}
LOAD_MODES = {"size": "paged", "hierarchy": "elements"}

logging.getLogger("unstructured").setLevel(logging.ERROR)  # hide "libmagic is unavailable" etc.


# ---------- opening the store ----------

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def get_embeddings(model_name: str = EMBEDDING_MODEL) -> Embeddings:
    """The free local embedding model (downloaded once, then cached). Uses the Mac GPU if available."""
    import torch
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "mps" if torch.backends.mps.is_available() else "cpu"},
        encode_kwargs={"normalize_embeddings": True},  # cosine similarity works best with this model
    )


def load_vector_store(
    embeddings: Embeddings, persist_directory: str | Path = DEFAULT_DIR,
    collection_name: str | None = None, strategy: str = DEFAULT_STRATEGY,
) -> Chroma:
    """Open (or create, if it doesn't exist yet) a Chroma collection saved on disk.

    By default it opens the collection of the chunking `strategy` ("size" or "hierarchy").
    """
    name = collection_name or COLLECTIONS[check_strategy(strategy)]
    return Chroma(collection_name=name, embedding_function=embeddings, persist_directory=str(persist_directory))


SOURCE_FILE_TYPES = {"documents": ["pdf", "txt", "docx"], "wikipedia": ["wikipedia"], "web": ["web"]}


def source_filter(sources: list[str]) -> dict | None:
    """Chroma filter that keeps only chunks from the given sources ("documents", "wikipedia", "web").

    Returns None (no filter) when all sources are allowed.
    """
    if set(SOURCE_FILE_TYPES) <= set(sources):
        return None
    return {"file_type": {"$in": [t for s in sources for t in SOURCE_FILE_TYPES[s]]}}


def print_search_results(store: Chroma, question: str, k: int = 4, width: int = 300) -> None:
    """Print the top-k passages the store retrieves for `question`, with score and source."""
    print(f"Q: {question}")
    for rank, (doc, score) in enumerate(store.similarity_search_with_relevance_scores(question, k=k), 1):
        print(f"  {rank}. score {score:.3f} | {chunk_label(doc.metadata)}")
        print(f"     {' '.join(doc.page_content.split())[:width]}...")
    print()


# ---------- adding and removing ----------

def remove_source(store: Chroma, source: str) -> int:
    """Delete every chunk whose `source` is this file name, article title or URL. Returns the count."""
    ids = store.get(where={"source": source}, include=[])["ids"]
    if ids:
        store.delete(ids=ids)
    return len(ids)


def upsert_chunks(store: Chroma, chunks: list[Document], batch_size: int = 100) -> int:
    """Add chunks, first removing anything stored before under the same `source`.

    Chunks get stable ids ("<source>::0", "<source>::1", ...), so re-adding the same
    file, Wikipedia article or web page replaces it instead of duplicating it.
    Returns the number of chunks added.
    """
    by_source = defaultdict(list)
    for chunk in chunks:
        by_source[chunk.metadata["source"]].append(chunk)
    for source, group in by_source.items():
        remove_source(store, source)
        ids = [f"{source}::{i}" for i in range(len(group))]
        for start in range(0, len(group), batch_size):  # batches keep memory use flat
            store.add_documents(group[start:start + batch_size], ids=ids[start:start + batch_size])
    return len(chunks)


# ---------- files ----------

def file_hash(path: str | Path) -> str:
    """SHA-256 of a file's contents: changes whenever the file changes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def iter_files(folder: str | Path, recursive: bool = True) -> Iterator[Path]:
    """Yield every PDF/TXT/DOCX file in `folder` (and subfolders), skipping hidden and Word "~$" files."""
    pattern = "**/*" if recursive else "*"
    for path in sorted(Path(folder).glob(pattern)):
        if (path.is_file() and path.suffix.lower().lstrip(".") in FILE_TYPES
                and not path.name.startswith((".", "~$"))):
            yield path


def stored_files(store: Chroma) -> dict[str, str]:
    """{source: file_hash} for every file in the store (Wikipedia and web chunks are left out)."""
    metadatas = store.get(include=["metadatas"])["metadatas"]
    return {m["source"]: m["file_hash"] for m in metadatas if m and "file_hash" in m}


def _clean(doc: Document, folder: Path, hashes: dict[str, str], mode: str = "paged") -> Document:
    """Replace unstructured's metadata (full paths, coordinates, link lists that Chroma can't
    store) with the simple fields the rest of the project uses. In "elements" mode the element's
    category, depth and page are kept too (as "category", "category_depth", "page_number"), for the
    hierarchy chunking; they are not stored with the chunks."""
    path = Path(doc.metadata["source"])
    source = path.relative_to(folder).as_posix()
    metadata = {"source": source, "file_type": path.suffix.lower().lstrip("."), "file_hash": hashes[source]}
    if mode == "elements":
        for key in ("category", "category_depth", "page_number"):
            if doc.metadata.get(key) is not None:
                metadata[key] = doc.metadata[key]
        if metadata["file_type"] != "pdf":  # DOCX "pages" are just page breaks: don't cite them
            metadata.pop("page_number", None)
    elif metadata["file_type"] == "pdf" and "page_number" in doc.metadata:
        metadata["page"] = doc.metadata["page_number"]
    return Document(page_content=doc.page_content, metadata=metadata)


def load_folder(folder: str | Path, recursive: bool = True, exclude: list[str] = (),
                show_progress: bool = True, mode: str = "paged") -> list[Document]:
    """Load the PDF/TXT/DOCX files in `folder` with DirectoryLoader + UnstructuredFileLoader.

    `exclude` lists file paths (relative to `folder`) to leave out. Files that fail to load are
    skipped with a warning. Returns cleaned Documents: with mode="paged", one per PDF page and one
    per other file; with mode="elements", one per heading/paragraph/list item.
    """
    folder = Path(folder).resolve()
    hashes = {p.relative_to(folder).as_posix(): file_hash(p) for p in iter_files(folder, recursive)}
    loader = DirectoryLoader(
        str(folder),
        glob=[f"*.{t}" for t in FILE_TYPES],
        recursive=recursive,
        exclude=[str(folder / e) for e in exclude],
        loader_cls=UnstructuredFileLoader,
        loader_kwargs={**UNSTRUCTURED_KWARGS, "mode": mode},
        silent_errors=True,       # one broken file shouldn't stop the rest
        show_progress=show_progress,
    )
    return [_clean(doc, folder, hashes, mode) for doc in loader.load()
            if Path(doc.metadata["source"]).relative_to(folder).as_posix() in hashes]


def _chunk_files(docs: list[Document], strategy: str, chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split loaded files with the chosen strategy, tagging every chunk with it."""
    if strategy == "size":
        chunks = split_documents(docs, chunk_size, chunk_overlap)
    else:
        elements_by_source = defaultdict(list)
        for el in docs:
            elements_by_source[el.metadata["source"]].append(el)
        chunks = []
        for source, elements in elements_by_source.items():
            m = elements[0].metadata
            chunks += split_elements(elements, {k: m[k] for k in ("source", "file_type", "file_hash")})
    for chunk in chunks:
        chunk.metadata["chunking"] = strategy
    return chunks


def index_folder(
    store: Chroma, folder: str | Path = "data/genz_docs", recursive: bool = True,
    remove_missing: bool = False, chunk_size: int = 1000, chunk_overlap: int = 200,
    verbose: bool = True, strategy: str = DEFAULT_STRATEGY,
) -> dict[str, list[str]]:
    """Bring the store up to date with the files in `folder`.

    New and changed files are loaded with DirectoryLoader (unchanged ones are excluded, so they
    aren't even read), split into chunks with the chunking `strategy` ("size": chunk_size and
    chunk_overlap; "hierarchy": headings and paragraphs) and stored, replacing older chunks of the
    same file. Use the store of the same strategy (load_vector_store(..., strategy=...)).
    With remove_missing=True, files that are in the store but no longer in the folder are deleted.

    Returns {"added": [...], "updated": [...], "unchanged": [...], "removed": [...], "failed": [...]}.
    """
    folder = Path(folder).resolve()
    stored = stored_files(store)
    current = {p.relative_to(folder).as_posix(): file_hash(p) for p in iter_files(folder, recursive)}
    unchanged = sorted(s for s, h in current.items() if stored.get(s) == h)
    to_load = sorted(set(current) - set(unchanged))
    summary = {"added": [], "updated": [], "unchanged": unchanged, "removed": [], "failed": []}

    if to_load:
        docs = load_folder(folder, recursive, exclude=unchanged, show_progress=verbose,
                           mode=LOAD_MODES[check_strategy(strategy)])
        chunks_by_source = defaultdict(list)
        for chunk in _chunk_files(docs, strategy, chunk_size, chunk_overlap):
            chunks_by_source[chunk.metadata["source"]].append(chunk)
        for source in to_load:
            chunks = chunks_by_source.get(source)
            if not chunks:  # failed to load, or no text in it
                summary["failed"].append(source)
                if verbose:
                    print(f"{source}: FAILED (could not load, or no text)")
                continue
            upsert_chunks(store, chunks)
            status = "updated" if source in stored else "added"
            summary[status].append(source)
            if verbose:
                print(f"{source}: {len(chunks)} chunks {status}")

    if remove_missing:
        for source in sorted(set(stored) - set(current)):
            n = remove_source(store, source)
            summary["removed"].append(source)
            if verbose:
                print(f"{source}: removed ({n} chunks), no longer in the folder")

    if verbose:
        print(", ".join(f"{len(v)} {k}" for k, v in summary.items()),
              f"| {store._collection.count()} chunks in store")
    return summary


# ---------- Wikipedia and web pages ----------

def index_online(
    store: Chroma, strategy: str = DEFAULT_STRATEGY, wikipedia_titles: list[str] = GENZ_WIKI_TITLES,
    web_queries: list[str] = GENZ_WEB_QUERIES, web_results_per_query: int = 5, verbose: bool = True,
) -> int:
    """Download the Wikipedia articles and web search results, split them with `strategy` and add
    them to the store (replacing earlier copies of the same article or page). Returns the chunk count."""
    docs = load_wikipedia(wikipedia_titles) if wikipedia_titles else []
    if web_queries:
        docs += load_web_search(web_queries, web_results_per_query,
                                skip_domains=("wikipedia.org",) if wikipedia_titles else ())
    chunks = split(docs, check_strategy(strategy))
    for chunk in chunks:
        chunk.metadata["chunking"] = strategy
    upsert_chunks(store, chunks)
    if verbose:
        print(f"online ({strategy}): {len(docs)} articles/pages -> {len(chunks)} chunks "
              f"| {store._collection.count()} chunks in store")
    return len(chunks)


def chunk_stats(store: Chroma) -> dict:
    """Number of chunks and their average / min / max length, overall and per file type."""
    data = store.get(include=["documents", "metadatas"])
    lengths = [len(d) for d in data["documents"]]
    by_type = defaultdict(int)
    for m in data["metadatas"]:
        by_type[(m or {}).get("file_type", "?")] += 1
    if not lengths:
        return {"chunks": 0, "by_type": {}}
    return {"chunks": len(lengths), "avg_chars": round(sum(lengths) / len(lengths)),
            "min_chars": min(lengths), "max_chars": max(lengths), "by_type": dict(sorted(by_type.items()))}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build or update the vector store(s).")
    parser.add_argument("--strategy", choices=[*STRATEGIES, "both"], default="both")
    parser.add_argument("--folder", default=str(Path(__file__).parent / "data" / "genz_docs"))
    parser.add_argument("--db", default=str(Path(__file__).parent / DEFAULT_DIR))
    parser.add_argument("--online", action="store_true", help="also (re)load Wikipedia and web pages")
    args = parser.parse_args()

    embeddings = get_embeddings()
    for strat in STRATEGIES if args.strategy == "both" else [args.strategy]:
        print(f"\n=== {strat}: {STRATEGIES[strat]} (collection {COLLECTIONS[strat]}) ===")
        store = load_vector_store(embeddings, args.db, strategy=strat)
        index_folder(store, args.folder, remove_missing=True, strategy=strat)
        if args.online:
            index_online(store, strat)
        print(chunk_stats(store))
