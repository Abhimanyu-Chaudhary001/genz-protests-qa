"""Two ways to split documents into chunks for the vector store.

    "size"       By absolute size: fixed ~1000-character chunks with 200 characters of overlap,
                 cut at the best break nearby (paragraph, line, sentence, word). Ignores the
                 document's structure, so a chunk can start in one section and end in the next.

    "hierarchy"  By document hierarchy: follows the document's own structure. A new chunk starts at
                 every heading, paragraphs are kept whole and grouped up to `max_chars` within one
                 section, and each chunk starts with its section path ("Background > Protests") and
                 records it in metadata["section"]. Only a paragraph longer than `max_chars` is cut.
                 Sections shorter than `combine_under` characters are merged with the next one, so a
                 run of short headings (or table cells that look like headings in a PDF) doesn't
                 become a chunk of its own.

Both take LangChain Documents and return chunk Documents with the original metadata kept.

    chunks = split(docs, "hierarchy")          # Wikipedia / web pages (markdown-style headings)
    chunks = split_elements(elements, ...)     # files loaded as unstructured elements
"""

import re
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from document_loader import split_documents

STRATEGIES = {
    "size": "By size (1000 characters)",
    "hierarchy": "By document structure (headings and paragraphs)",
}
DEFAULT_STRATEGY = "size"

# unstructured element types that are page furniture, not content
SKIP_CATEGORIES = {"Header", "Footer", "PageNumber", "PageBreak", "Image", "FigureCaption"}
MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
# Numbered chapter headings such as "1. EXECUTIVE SUMMARY" or "4.1 LOSS OF POLICE CONTROL", which
# PDF parsing often reports as list items rather than titles.
NUMBERED_HEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)\.?\s+\S")


@dataclass
class Block:
    """One piece of a document's structure: a heading or a paragraph (list item, table...)."""
    text: str
    heading_level: int | None = None  # 1 = top-level heading; None = body text
    page: int | None = None


def check_strategy(strategy: str) -> str:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunking strategy {strategy!r}; choose one of {list(STRATEGIES)}")
    return strategy


# ---------- turning documents into blocks ----------

def blocks_from_text(text: str) -> list[Block]:
    """Blocks from plain text: markdown headings ("## Background") and blank-line separated paragraphs."""
    blocks = []
    for para in re.split(r"\n\s*\n", text):
        lines = []
        for line in para.strip().splitlines():
            if m := MARKDOWN_HEADING.match(line.strip()):
                if lines:
                    blocks.append(Block("\n".join(lines)))
                    lines = []
                blocks.append(Block(m.group(2), heading_level=len(m.group(1))))
            elif line.strip():
                lines.append(line.strip())
        if lines:
            blocks.append(Block("\n".join(lines)))
    return blocks


def _heading_level(text: str, category: str | None, depth) -> int | None:
    """Heading level of an element, or None for body text."""
    if len(text) > 120:
        return None
    m = NUMBERED_HEADING.match(text)
    if m and (text.isupper() or category == "Title"):
        return m.group(1).count(".") + 1           # "4" -> 1, "4.1" -> 2
    if category == "Title":
        return int(depth or 0) + 1
    return None


def blocks_from_elements(elements: list[Document]) -> list[Block]:
    """Blocks from unstructured elements (mode="elements"): Title elements and numbered upper-case
    lines become headings; page furniture (headers, footers, page numbers) is dropped."""
    blocks = []
    for el in elements:
        category = el.metadata.get("category")
        text = el.page_content.strip()
        if not text or category in SKIP_CATEGORIES:
            continue
        level = _heading_level(text, category, el.metadata.get("category_depth"))
        blocks.append(Block(text, heading_level=level, page=el.metadata.get("page_number")))
    return blocks


# ---------- grouping blocks into chunks ----------

def chunk_blocks(
    blocks: list[Block], metadata: dict, max_chars: int = 1500, combine_under: int = 300,
    min_chars: int = 100,
) -> list[Document]:
    """Group blocks into chunks that follow the document's sections (see the module docstring)."""
    long_splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars, chunk_overlap=150, separators=["\n", ". ", " ", ""])
    chunks: list[Document] = []
    path: list[tuple[int, str]] = []          # current heading path: [(level, title), ...]
    section, parts, pages = "", [], []        # the chunk being built

    def body_len() -> int:
        return sum(len(p) for p in parts)

    def flush():
        nonlocal parts, pages
        text = "\n\n".join(parts).strip()
        if len(text) >= min_chars:
            header = f"{section}\n\n" if section and not text.startswith(section) else ""
            meta = {**metadata, "section": section} if section else dict(metadata)
            meta.pop("page", None)
            if pages:
                meta["page"] = pages[0]
                if pages[-1] != pages[0]:
                    meta["page_end"] = pages[-1]
            chunks.append(Document(page_content=header + text, metadata=meta))
        parts, pages = [], []

    for block in blocks:
        if block.heading_level is not None:
            # A new section starts here, unless what we have so far is too short to stand alone.
            if body_len() >= combine_under:
                flush()
            while path and path[-1][0] >= block.heading_level:
                path.pop()
            path.append((block.heading_level, block.text))
            if not parts:  # the chunk is named after the section it starts in
                section = " > ".join(title for _, title in path)
            else:
                parts.append(block.text)
            continue

        pieces = [block.text] if len(block.text) <= max_chars else long_splitter.split_text(block.text)
        for piece in pieces:
            if parts and body_len() + len(piece) > max_chars:
                flush()  # section continues in the next chunk, under the same heading
            parts.append(piece)
            if block.page is not None and (not pages or pages[-1] != block.page):
                pages.append(block.page)
    flush()
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
    return chunks


# ---------- entry points ----------

def split(docs: list[Document], strategy: str = DEFAULT_STRATEGY, **kwargs) -> list[Document]:
    """Split text Documents (Wikipedia articles, web pages, TXT/DOCX text) with either strategy."""
    if check_strategy(strategy) == "size":
        return split_documents(docs, **kwargs)
    chunks = []
    for doc in docs:
        blocks = blocks_from_text(doc.page_content)
        if "page" in doc.metadata:  # a PDF page loaded as text
            for b in blocks:
                b.page = doc.metadata["page"]
        chunks += chunk_blocks(blocks, doc.metadata, **kwargs)
    return chunks


def split_elements(elements: list[Document], metadata: dict, **kwargs) -> list[Document]:
    """Hierarchy chunks for one file loaded as unstructured elements."""
    return chunk_blocks(blocks_from_elements(elements), metadata, **kwargs)


def chunk_label(metadata: dict) -> str:
    """Short citation for a chunk: 'file.pdf, pages 4-5 (Section > Subsection)' or a web title."""
    label = metadata.get("source", "unknown")
    if "page" in metadata:
        end = metadata.get("page_end")
        label += f", pages {metadata['page']}-{end}" if end else f", page {metadata['page']}"
    if metadata.get("section"):  # the most specific heading is the useful part
        label += f" ({metadata['section'].split(' > ')[-1][:70]})"
    if metadata.get("url") and metadata["url"] != metadata.get("source"):
        label += f" ({metadata['url']})"
    return label
