"""Load PDF, TXT and DOCX documents from a folder, Wikipedia articles and web search results,
and split them into chunks."""

import io
import logging
import re
import time
import urllib.parse
from collections.abc import Callable, Iterable
from pathlib import Path

import docx
import requests
import trafilatura
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.ERROR)  # hide harmless font warnings

# Wikipedia asks for a descriptive User-Agent; many news sites block anything but a browser one.
WIKI_HEADERS = {"User-Agent": "QA-document-loader/1.0 (educational project)"}
WEB_HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                             "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"}

GENZ_WIKI_TITLES = [
    "Gen Z protests",
    "Gen Z protests in Asia",
    "2025 Nepalese Gen Z protests",
    "Kenya Finance Bill protests",
    "2025 Malagasy protests",
    "2025 Moroccan Gen Z protests",
]

GENZ_WEB_QUERIES = [
    "Nepal Gen Z protests 2025 analysis",
    "Gen Z protests around the world 2025",
]


# ---------- shared helpers ----------

def _as_list(items: str | Iterable[str]) -> list[str]:
    """Let functions accept either one string or a list of strings."""
    return [items] if isinstance(items, str) else list(items)


def _retry(call: Callable, should_retry: Callable[[Exception], bool], attempts: int = 5):
    """Run `call()`, trying again when `should_retry(error)`.

    Waits as long as the server's Retry-After header asks, or else 2, 4, 8... seconds.
    """
    for attempt in range(attempts):
        try:
            return call()
        except Exception as e:
            if attempt == attempts - 1 or not should_retry(e):
                raise
            response = getattr(e, "response", None)
            retry_after = response.headers.get("Retry-After", "") if response is not None else ""
            time.sleep(int(retry_after) + 1 if retry_after.isdigit() else 2 ** (attempt + 1))


def _make_doc(text: str, source: str, file_type: str, title: str | None = None, **metadata) -> Document:
    """Build a Document; if `title` is given, make sure the text starts with it."""
    if title and not text.startswith(title):
        text = f"{title}\n\n{text}"
    return Document(page_content=text, metadata={"source": source, "file_type": file_type, **metadata})


def _pdf_pages(pdf, source: str, file_type: str, **metadata) -> list[Document]:
    """One Document per non-empty PDF page. `pdf` is a file path or a file-like object."""
    return [
        _make_doc(text, source, file_type, page=i, **metadata)
        for i, page in enumerate(PdfReader(pdf).pages, start=1)
        if (text := page.extract_text() or "").strip()
    ]


# ---------- local files ----------

def _load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_docx(path: Path) -> str:
    return "\n\n".join(p.text for p in docx.Document(path).paragraphs if p.text.strip())


TEXT_LOADERS = {".txt": _load_txt, ".docx": _load_docx}  # PDFs are handled page by page
SUPPORTED_SUFFIXES = {".pdf", *TEXT_LOADERS}


def load_file(path: str | Path) -> list[Document]:
    """Load one PDF, TXT or DOCX file (one Document per PDF page, one for other files)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_pages(path, path.name, "pdf")
    if suffix in TEXT_LOADERS:
        return [_make_doc(TEXT_LOADERS[suffix](path), path.name, suffix.lstrip("."))]
    raise ValueError(f"Unsupported file type: {path.name} (supported: {', '.join(sorted(SUPPORTED_SUFFIXES))})")


def load_documents(folder: str | Path) -> list[Document]:
    """Load every PDF, TXT and DOCX file in `folder`."""
    docs = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            docs += load_file(path)
    return docs


# ---------- Wikipedia ----------

def _wiki_api(params: dict, lang: str = "en") -> dict:
    """Call the Wikipedia API, retrying if it says we're sending too many requests."""
    def call():
        resp = requests.get(f"https://{lang}.wikipedia.org/w/api.php", headers=WIKI_HEADERS, timeout=30,
                            params={**params, "format": "json", "formatversion": 2})
        resp.raise_for_status()
        return resp.json()

    rate_limited = lambda e: isinstance(e, requests.HTTPError) and e.response.status_code in (429, 503)
    return _retry(call, rate_limited)


def search_wikipedia(query: str, limit: int = 5, lang: str = "en") -> list[str]:
    """Return the titles of the top `limit` Wikipedia articles matching `query`."""
    result = _wiki_api({"action": "query", "list": "search", "srsearch": query, "srlimit": limit}, lang)
    return [hit["title"] for hit in result["query"]["search"]]


def load_wikipedia(titles: str | list[str], lang: str = "en") -> list[Document]:
    """Fetch the full plain text of Wikipedia articles, one Document per article.

    Titles that don't exist are skipped; redirects are followed.
    """
    docs = []
    for title in _as_list(titles):
        page = _wiki_api({"action": "query", "prop": "extracts|info", "explaintext": 1,
                          "inprop": "url", "redirects": 1, "titles": title}, lang)["query"]["pages"][0]
        if page.get("missing") or not page.get("extract", "").strip():
            print(f"Wikipedia: no article found for {title!r}, skipped")
            continue
        # Turn "== Heading ==" markup into markdown headings ("## Heading"), so the hierarchy
        # chunking strategy can see the article's sections.
        text = re.sub(r"\n*(=+) *(.+?) *=+\n*",
                      lambda m: f"\n\n{'#' * len(m.group(1))} {m.group(2)}\n\n", page["extract"]).strip()
        docs.append(_make_doc(text, page["title"], "wikipedia", title=page["title"], url=page["fullurl"]))
        time.sleep(1)  # be polite to Wikipedia between articles
    return docs


# ---------- web search ----------

def search_web(query: str, max_results: int = 5) -> list[dict]:
    """Search the web with DuckDuckGo (no API key needed).

    Returns a list of {"title", "url", "snippet"} dicts; empty if the search keeps failing.
    """
    try:  # DDGSException is also what DuckDuckGo raises when it's rate-limiting us
        results = _retry(lambda: DDGS().text(query, max_results=max_results),
                         lambda e: isinstance(e, DDGSException), attempts=3)
    except DDGSException:
        print(f"Web search: no results for {query!r} (search may be rate-limited), skipped")
        return []
    return [{"title": r["title"], "url": r["href"], "snippet": r.get("body", "")} for r in results]


def _load_web_page(url: str) -> list[Document]:
    """Download one page: main article text for HTML, one Document per page for PDFs."""
    resp = requests.get(url, headers=WEB_HEADERS, timeout=20)
    resp.raise_for_status()
    if "pdf" in resp.headers.get("Content-Type", "") or url.lower().endswith(".pdf"):
        return _pdf_pages(io.BytesIO(resp.content), url, "web", url=url)
    # Markdown output keeps the page's headings ("## ..."), which the hierarchy chunking uses.
    text = trafilatura.extract(resp.text, url=url, include_comments=False, include_tables=True,
                               output_format="markdown")
    if not text:
        return []
    meta = trafilatura.extract_metadata(resp.text, default_url=url)
    title = meta.title if meta and meta.title else url
    return [_make_doc(text, title, "web", title=title, url=url)]


def load_web_pages(urls: str | list[str], min_words: int = 100) -> list[Document]:
    """Download web pages and keep only their main text (no menus, ads or footers).

    Pages that fail to download, or have fewer than `min_words` words of text, are skipped.
    """
    docs = []
    for url in _as_list(urls):
        try:
            new = _load_web_page(url)
        except requests.RequestException as e:
            print(f"Web: could not download {url} ({e.__class__.__name__}), skipped")
            continue
        if sum(len(d.page_content.split()) for d in new) < min_words:
            print(f"Web: too little text on {url}, skipped")
            continue
        docs += new
    return docs


def load_web_search(
    queries: str | list[str], max_results: int = 5, skip_domains: tuple[str, ...] = ()
) -> list[Document]:
    """Search the web for each query and load the full text of up to `max_results` pages per query.

    Many sites block automated downloads, so this looks through up to 3x as many search
    results as needed and keeps the first `max_results` pages that load. Each URL is loaded
    only once across all queries. Use `skip_domains` to leave out sites, e.g.
    ("wikipedia.org",) when you already load Wikipedia separately.
    """
    seen, docs = set(), []
    for query in _as_list(queries):
        loaded = 0
        for r in search_web(query, max_results * 3):
            if loaded >= max_results:
                break
            url = r["url"]
            if url in seen or urllib.parse.urlparse(url).netloc.endswith(skip_domains):
                continue
            seen.add(url)
            new = load_web_pages(url)
            for doc in new:
                doc.metadata["search_query"] = query
            docs += new
            loaded += bool(new)
    return docs


# ---------- splitting ----------

def split_documents(
    docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200, min_chars: int = 100
) -> list[Document]:
    """Split Documents into overlapping chunks, keeping each chunk's metadata.

    Chunks shorter than `min_chars` (e.g. a title cut off on its own before a long first
    paragraph) are dropped: they carry no information but still win searches.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    return [c for c in splitter.split_documents(docs) if len(c.page_content.strip()) >= min_chars]


def load_and_split(
    folder: str | Path | None = "data/genz_docs",
    wikipedia_titles: str | list[str] | None = None,
    web_queries: str | list[str] | None = None,
    web_results_per_query: int = 5,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Load all PDF/TXT/DOCX files in `folder`, any `wikipedia_titles`, and the pages found by
    searching the web for `web_queries`, and return them all as chunks.

    Pass folder=None to skip local files.
    """
    docs = load_documents(folder) if folder is not None else []
    if wikipedia_titles:
        docs += load_wikipedia(wikipedia_titles)
    if web_queries:
        # Wikipedia is loaded separately (cleaner text), so leave it out of web results.
        skip = ("wikipedia.org",) if wikipedia_titles else ()
        docs += load_web_search(web_queries, web_results_per_query, skip_domains=skip)
    return split_documents(docs, chunk_size, chunk_overlap)


if __name__ == "__main__":
    from collections import Counter

    chunks = load_and_split(Path(__file__).parent / "data" / "genz_docs", GENZ_WIKI_TITLES, GENZ_WEB_QUERIES)
    print(f"{len(chunks)} chunks")
    for source, n in sorted(Counter(c.metadata["source"] for c in chunks).items()):
        print(f"  {n:4d}  {source}")
    print("\nSample chunk:\n", chunks[0].metadata, "\n", chunks[0].page_content[:300])
