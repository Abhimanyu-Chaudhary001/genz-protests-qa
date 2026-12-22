"""Check whether the vector store retrieves relevant passages for a query.

Run from the project folder with the QA environment:

    conda activate QA
    python check_retrieval.py                                  # default query: "how many students were killed"
    python check_retrieval.py "why was social media banned" --k 8 \
        --expect "ban|banned|blocked" --expect "social media|facebook|platform"

A passage counts as relevant when one of its sentences matches every --expect pattern
(case-insensitive regular expressions); that sentence is printed as the evidence. The script exits
with code 0 if at least one retrieved passage is relevant, 1 if none is.
"""

import argparse
import re
import sys

try:
    from vector_store import get_embeddings, index_folder, load_vector_store
except ModuleNotFoundError as e:  # usually: run from conda's base environment instead of QA
    sys.exit(f"Missing package '{e.name}' (Python: {sys.executable}).\n"
             "Activate the project environment first:  conda activate QA")

DEFAULT_QUERY = "how many students were killed"
# For the default query, a relevant sentence says how many people were killed: a death word,
# who died, and a number (written as digits or a word).
DEFAULT_EXPECT = [
    r"\b(?:killed|killing|died|dead|deaths?|death toll|shot dead|lost their lives)\b",
    r"\b(?:students?|protesters?|demonstrators?|youths?|young people|child(?:ren)?|civilians?|people|persons)\b",
    r"\b\d+\b|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy)\b",
]


def matching_sentences(text: str, patterns: list[re.Pattern]) -> list[str]:
    """Sentences of `text` that match every pattern."""
    # Split after . ! ? -- also when a footnote number follows the full stop ("killed.12 The ...").
    sentences = re.split(r"(?<=[.!?])\d*\s+", " ".join(text.split()))
    return [s.strip() for s in sentences if all(p.search(s) for p in patterns)]


def check(query: str, k: int, expect: list[str], folder: str, db: str) -> bool:
    store = load_vector_store(get_embeddings(), persist_directory=db)
    index_folder(store, folder, verbose=False)  # make sure the store matches the folder (fast if unchanged)
    patterns = [re.compile(p, re.IGNORECASE) for p in expect]

    print(f'Query: "{query}"  |  top {k} of {store._collection.count()} chunks\n')
    results = store.similarity_search_with_relevance_scores(query, k=k)
    relevant_ranks = []
    for rank, (doc, score) in enumerate(results, 1):
        m = doc.metadata
        where = m["source"] + (f", page {m['page']}" if "page" in m else "")
        evidence = matching_sentences(doc.page_content, patterns)
        if evidence:
            relevant_ranks.append(rank)
        print(f"{rank}. [{'RELEVANT' if evidence else 'not relevant'}]  score {score:.3f}  |  {where}")
        for sentence in evidence[:3]:
            print(f"     > {sentence[:300]}")
        if not evidence:
            print(f"     {' '.join(doc.page_content.split())[:200]}...")
        print()

    print("-" * 80)
    if relevant_ranks:
        print(f"PASS: {len(relevant_ranks)}/{len(results)} retrieved passages are relevant "
              f"(first at rank {relevant_ranks[0]}; precision@{k} = {len(relevant_ranks) / len(results):.2f})")
    else:
        print(f"FAIL: none of the top {k} passages match all of: {expect}")
    return bool(relevant_ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="?", default=DEFAULT_QUERY)
    parser.add_argument("--k", type=int, default=5, help="number of passages to retrieve (default 5)")
    parser.add_argument("--expect", action="append",
                        help="regex a relevant passage must match; repeat for several (default: patterns "
                             "for the default query)")
    parser.add_argument("--folder", default="data/genz_docs", help="documents folder (default data/genz_docs)")
    parser.add_argument("--db", default="chroma_db", help="Chroma directory (default chroma_db)")
    args = parser.parse_args()
    expect = args.expect or (DEFAULT_EXPECT if args.query == DEFAULT_QUERY else None)
    if expect is None:
        parser.error("give at least one --expect pattern for a custom query")
    sys.exit(0 if check(args.query, args.k, expect, args.folder, args.db) else 1)
