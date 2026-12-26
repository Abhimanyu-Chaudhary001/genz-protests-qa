# Gen Z Protests Q&A

A question-answering system about the Gen Z protests and youth uprisings (Nepal 2025, Kenya, Bangladesh,
Madagascar, Morocco, Indonesia and others). It answers from a library of reports, Wikipedia and live web
search, and cites the source of each fact.

![The Streamlit app answering "who is sushila karki" in Fast mode, with numbered sources](docs/app-screenshot.png)

*The web app (`streamlit run app.py`) in Fast mode: one search, one Gemini call, cited sources.*

```
question ─► supervisor agent (Gemini)
               ├─► documents_agent ─► search_documents ─► Chroma vector store (your files + Wikipedia + web)
               ├─► wikipedia_agent ─► wikipedia_search / wikipedia_read ─► Wikipedia API
               └─► web_agent       ─► web_search / web_read ─► DuckDuckGo + page download
            ◄── final answer with sources
```

## Project layout

| Path | What it is |
|---|---|
| `QA.ipynb` | Main notebook: load data, build the vector store, create the agents, ask questions |
| `document_loader.py` | Loads PDF/TXT/DOCX files, Wikipedia articles and web pages; splits text into chunks |
| `chunking.py` | The two chunking strategies: by size and by document structure |
| `vector_store.py` | Embedding model, Chroma store, and `index_folder()` that keeps the store in sync with a folder |
| `agents.py` | Supervisor and subagents (Google Gemini) |
| `rag_chain.py` | Fast mode: a simple RAG chain (LangChain runnables, one Gemini call) |
| `app.py` | Streamlit chat app (fast, agents or search-only mode) |
| `docs/` | Screenshot used in this README |
| `check_retrieval.py` | Command-line check that the vector store retrieves relevant passages for a query |
| `data/genz_docs/` | Source documents (5 PDF, 5 TXT, 5 DOCX): Nepal, Kenya, Bangladesh, Madagascar, Morocco, Indonesia and global overviews |
| `chroma_db/` | The vector database (created on first run; not committed) |
| `.env` | Your Gemini API key (not committed) |
| `requirements.txt` | Python packages |

## Setup

**1. Environment** (conda, Python 3.12). The project's environment is called `QA`:

```bash
conda create -n QA python=3.12
conda activate QA
pip install -r requirements.txt
python -m ipykernel install --user --name qa --display-name "Python (QA)"
```

`sentence-transformers` installs PyTorch, and `unstructured[pdf,docx]` is also large, so the install
takes a few minutes.

**2. Gemini API key.** Create a key in [Google AI Studio](https://aistudio.google.com/apikey), then copy
the template and put your key in it:

```bash
cp .env.example .env      # then edit .env:  GOOGLE_API_KEY=your-key-here
```

`.env` is listed in `.gitignore`. Never commit it or paste the key anywhere public.

**3. Optional:** `brew install libmagic` silences an `unstructured` warning about file-type detection.

## Usage

### Web app (Streamlit)

```bash
conda activate QA
streamlit run app.py
```

This opens a chat page in your browser (http://localhost:8501). In the sidebar:

- **Mode:**
  - *Fast (1 Gemini call)* (default): searches the vector store once and asks Gemini once. A few seconds.
  - *Agents (Gemini)* plans several searches, including live Wikipedia and web lookups, and shows each
    agent step live. Slower (1–5 minutes) but more thorough.
  - *Search only (no LLM)* instantly shows the closest passages from the vector store, with no API key
    and no quota used.
- **Sources:** tick documents, Wikipedia and/or web search.

**Follow-up questions** work in every mode (for example "How many students were killed in Nepal?" then
"Who was blamed?"). Each mode uses the last 3 questions and answers:

| Mode | How it uses the earlier messages |
|---|---|
| Fast | Gemini first rewrites the follow-up into a full question for the search (shown as *Searched for*), then answers with the chat in the prompt. One extra Gemini call. |
| Agents | The supervisor calls its `get_chat_history` tool when needed, then writes complete questions for the subagents. |
| Search only | No LLM: it also searches for the previous question plus the new one, and keeps the best passages. |

Use **Clear chat** to start a new topic.

**History only when needed.**

- *Agents:* the supervisor decides. It has a `get_chat_history` tool and calls it only when the question
  looks like a follow-up; otherwise no history is sent. The app shows whether it read the history.
- *Fast:* there is no supervisor, so before a follow-up one short Gemini call sees only the previous and
  the new question (not the long answers) and replies YES or NO. With NO, the question is answered on its
  own (no history, no rewrite call). If the check fails, the history is sent to be safe. The prompt is
  `HISTORY_CHECK_PROMPT` in `rag_chain.py`.

On startup the app loads any new or changed files from `data/genz_docs/` into the vector store.
Wikipedia and web chunks appear in search-only mode only after notebook section 4–5 (or
`python vector_store.py --strategy both --online`) has added them.

The **Chunking** switch in the sidebar picks how the text was cut into pieces (see
[Chunking](#chunking)). Each choice has its own Chroma collection, so switching is instant.

### Notebook

Open `QA.ipynb`, choose the **Python (QA)** kernel, and run the cells in order:

1. Install packages.
2. Import libraries.
3. Load the embedding model.
4. Download Wikipedia articles and web search results.
5. Load everything into the Chroma vector store.
6. Create the agents.
7. Ask questions.

The first run downloads the embedding model (about 130 MB) and sets up `unstructured`. Both are cached
after that.

### In Python

```python
from vector_store import get_embeddings, load_vector_store, index_folder
from agents import GenZQAAgents

store = load_vector_store(get_embeddings())       # opens (or creates) chroma_db/
index_folder(store, "data/genz_docs")             # loads new or changed files only

agents = GenZQAAgents(store)                      # all subagents
print(agents.ask("Why did the Gen Z protests in Nepal start?"))
```

Choose which sources the supervisor may use:

```python
GenZQAAgents(store, sources=["documents"])               # your files only
GenZQAAgents(store, sources=["documents", "wikipedia"])  # files + Wikipedia, no web search
```

With a source disabled, the document search also leaves out that source's chunks stored in Chroma.

### Checking retrieval (no LLM, no API key)

```bash
conda activate QA
python check_retrieval.py                       # default query: "how many students were killed"
python check_retrieval.py --k 8
python check_retrieval.py "why was social media banned" --expect "ban|blocked" --expect "social media|platform"
```

A passage counts as relevant if one of its sentences matches every `--expect` pattern (case-insensitive
regular expressions), and that sentence is printed as evidence. The script exits with code 0 if anything
relevant is found and 1 if not, so it can be used in automated tests.

## How it works

### Loading and splitting

| Source | How it is retrieved | Function |
|---|---|---|
| Local files | `DirectoryLoader` + `UnstructuredFileLoader` (one Document per PDF page, one per TXT/DOCX file) | `vector_store.index_folder()` |
| Wikipedia | Wikipedia's official API returns the article as plain text (no scraping) | `document_loader.load_wikipedia()` |
| Web | DuckDuckGo search via the unofficial `ddgs` library; pages downloaded with `requests` and the main text extracted with `trafilatura` (scraping) | `document_loader.load_web_search()` |

### Chunking

Two strategies, in `chunking.py`. Each has its own Chroma collection.

| Strategy | How it cuts | Collection | Chunks (files + 6 articles + web) |
|---|---|---|---|
| **By size** (default) | `RecursiveCharacterTextSplitter`: pieces of 1000 characters with 200 overlap; pieces under 100 characters dropped | `genz_docs` | 830 |
| **By document structure** | Keeps whole paragraphs under their heading, up to 1500 characters; short sections are merged; each chunk starts with its heading path | `genz_docs_hierarchy` | 546 |

For structure, headings come from:
- files: `unstructured` elements (`Title`, and numbered upper-case lines such as `3. BACKGROUND`); headers, footers and page numbers are dropped
- Wikipedia: `== Section ==` turned into markdown headings
- web pages: markdown from `trafilatura`

Every chunk keeps its `source`, `file_type`, `chunking`, and `page` (PDFs) or `url` (Wikipedia and web).
Structure chunks also keep `section` (e.g. `Report > 3. BACKGROUND`) and `page_end`, so citations show the
section: `nepal_amnesty_briefing_dec2025.pdf, page 6 (3. BACKGROUND)`.

Build or update the stores from the command line:

```bash
python vector_store.py --strategy both            # files only
python vector_store.py --strategy both --online   # also Wikipedia and web
```

### Vector store

- **Embeddings:** `BAAI/bge-small-en-v1.5`, a free model that runs locally on the Mac GPU (`mps`) or the
  CPU. It produces 384-dimensional, normalized vectors and needs no API key.
- **Store:** Chroma, saved in `chroma_db/`.
- **Keeping it in sync:** `index_folder()` stores a SHA-256 hash of each file. Re-running it adds new
  files, replaces the chunks of changed files, and skips unchanged ones. With `remove_missing=True` it
  also removes files deleted from the folder. A file that fails to load is reported and the rest still
  load.
- **No duplicates:** `upsert_chunks()` gives chunks stable ids (`<source>::0`, `<source>::1`, ...), so
  re-adding a Wikipedia article or web page replaces the old copy.

### Fast mode (RAG chain)

`rag_chain.py` builds a chat-based LangChain chain out of runnables:

```
question + chat history
   ─► rewrite the follow-up into a full question (Gemini; skipped when there is no history)
   ─► retriever (top k chunks from Chroma)
   ─► chat prompt (instructions + passages, earlier messages, new question)
   ─► Gemini ─► answer
```

The closest chunks are pasted into the prompt as numbered passages, and Gemini answers citing them as
[1], [2]… It only sees what is already in the vector store, and it can't search again if the first
search misses.

`build_chat_rag_chain` wraps the chain in `RunnableWithMessageHistory`, so a `ChatMessageHistory`
(`InMemoryChatMessageHistory`, one per `session_id`) remembers the conversation for you: before each
call it puts the history into the prompt, and afterwards it saves the question and answer.

```python
from rag_chain import build_chat_rag_chain, get_session_history

chat = build_chat_rag_chain(vector_store, k=6, sources=["documents", "wikipedia", "web"])
config = {"configurable": {"session_id": "me"}}
chat.invoke({"question": "How many students were killed in Nepal?"}, config=config)
follow = chat.invoke({"question": "Who was blamed?"}, config=config)   # remembers the first answer
print(follow["search_query"])  # the rewritten question used for the search
print(follow["answer"])        # follow["docs"] holds the chunks it used
get_session_history("me").messages  # the saved conversation
```

`build_rag_chain` is the same chain without memory; pass `{"question", "chat_history": [messages]}` yourself.
In the app, every mode shares one `InMemoryChatMessageHistory` per browser tab, and *Clear chat* empties it.

Note: LangChain 1.6+ marks `InMemoryChatMessageHistory` and `RunnableWithMessageHistory` as deprecated
(to be removed in LangChain 2.0) in favour of LangGraph persistence. They still work in this version.

Or chat in the terminal: `python rag_chain.py` (an empty line quits).

The agents take the history as plain dicts:
`agents.ask("Who was blamed?", chat_history=[{"role": "user", "content": ...}, {"role": "assistant", "content": ...}])`.

### Agents

Each agent is a Gemini chat with tools (automatic function calling).

1. **Subagents** search with their tools and get raw text back: passages, a full article or a web page.
   Each writes a short answer with a source after every fact, using only what its tools returned.
2. **The supervisor** decides which subagents to ask, reads their answers and writes the final answer.
   It gives conflicting figures with their sources (for example, death tolls differ between reports) and
   says so when the sources don't answer the question.

Retrieval itself never calls an LLM. All summarizing and answering is done by Gemini, typically 5–15
calls per question.

**Models:** `gemini-3.5-flash`, then `gemini-3.8-flash`, then `gemini-3.5-flash-lite`
(`MODELS` in `agents.py`). If a model is overloaded (503) or rate-limited (429), the next one is used, and
once a model works, later calls start with it.

## Configuration

| Setting | Where | Default |
|---|---|---|
| Gemini models (in order of preference) | `agents.MODELS` | `gemini-3.5-flash`, `gemini-3.8-flash`, `gemini-3.5-flash-lite` |
| Tool calls per agent turn | `agents.MAX_TOOL_CALLS` | supervisor 6, subagent 8 |
| Embedding model | `vector_store.EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` |
| Store location / collections | `vector_store.DEFAULT_DIR`, `COLLECTIONS` | `chroma_db`; `genz_docs` (size), `genz_docs_hierarchy` (structure) |
| Chunking strategy | `strategy` argument, `chunking.DEFAULT_STRATEGY` | `size` |
| Chunk size / overlap (by size) | `chunk_size`, `chunk_overlap` arguments | 1000 / 200 characters |
| Max chunk / merge short sections (by structure) | `chunking.chunk_blocks(max_chars, combine_under)` | 1500 / 300 characters |
| Wikipedia articles / web queries to preload | `document_loader.GENZ_WIKI_TITLES`, `GENZ_WEB_QUERIES` | 6 articles, 2 queries |

If you change the embedding model or the chunk settings, delete `chroma_db/` and rebuild the store.

### LangSmith tracing (optional)

With `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_ENDPOINT` set (in `.env` or your shell),
every question is recorded at https://smith.langchain.com in the project `LANGSMITH_PROJECT`
(`genz-protests-qa`): Fast mode as `fast_rag_chain`, Agents mode as `GenZQAAgents.ask` with the
supervisor, subagents, tool calls and Gemini calls nested inside. Use the API address of your
LangSmith region (shown in LangSmith's settings); a key used on the wrong region gets "403 Forbidden".
Tracing sends questions, retrieved passages and answers to LangSmith; set `LANGSMITH_TRACING=false` to stop.

## Known limitations

- **Gemini free tier:** each question uses several calls, so the free quota runs out after a few
  questions (429 errors). Answers then come from the fallback model or fail until the quota resets.
- **Web scraping:**
  - Many sites (Bloomberg, Britannica, SSRN, ResearchGate) block automated downloads and are skipped.
  - The loader doesn't check `robots.txt` and presents itself as a browser.
  - Scraped articles are copyrighted: keep them for personal research and don't redistribute them.
  - DuckDuckGo may limit searches ("No results"), and results change from run to run.
- **Duplicates across sources:** a web result can repeat a document you already have (for example, the
  Harvard analysis is both a `.docx` file and a web page), which takes up two search results.
- **Citations:** the agents usually cite correctly but can make mistakes, such as a page number for a
  text file. Check important facts against the source.
- **Chunk boundaries:** with *by size*, a sentence can be split across two chunks, separating a number
  from its context. *By structure* avoids that but depends on headings: in some PDFs table cells (e.g.
  a glossary) are read as headings.
- **`langchain-community`** (needed for `DirectoryLoader`) is no longer actively maintained and shows a
  deprecation warning.

## Data sources

The files in `data/genz_docs/` are copies of work by the organizations below. They are included only for
research and educational use. Copyright stays with the original authors and publishers; read and cite
the originals. The `.txt` files are web pages saved as plain text. Most `.docx` files are article text
copied from the web pages listed, with menus and captions removed; `kenya_lo_finance_bill_brief.docx` is the
original Word file. If you are a rights holder and want a
file removed, please open an issue.

| File | Source |
|---|---|
| `nepal_amnesty_briefing_dec2025.pdf` | Amnesty International, *"We went there to raise our voice, not to be killed": Nepal's deadly crackdown on protesters* (Dec 2025): [amnesty.org](https://www.amnesty.org/en/documents/asa31/0529/2025/en/) |
| `nepal_isas_insights_768.pdf` | Puspa Sharma, *Unrest and Reckoning: Nepal's Political Watershed*, ISAS Insights No. 768, National University of Singapore (Sep 2025): [isas.nus.edu.sg](https://www.isas.nus.edu.sg/wp-content/uploads/2025/09/Insights-768-HS.pdf) |
| `global_genz_harvard_ash.pdf` | Erica Chenoweth & Matthew Cebul, *Why Gen-Z Is Rising*, Journal of Democracy 37(1), Jan 2026, Johns Hopkins University Press: [ash.harvard.edu](https://ash.harvard.edu/wp-content/uploads/2026/01/project_muse_977940.pdf) |
| `nepal_carnegie_genz_topple_government.txt` | Carnegie Endowment for International Peace, *From Streets to Discord: How Nepal's Gen Z Toppled a Government*: [carnegieendowment.org](https://carnegieendowment.org/research/2025/09/nepal-gen-z-topple-government?lang=en) |
| `global_cfr_genz_protests.txt` | Council on Foreign Relations, *How Global Gen Z Protests Have Shocked and Transformed Governments*: [cfr.org](https://cfr.org/article/how-global-gen-z-protests-have-shocked-and-transformed-governments) |
| `global_waging_nonviolence_tactics.txt` | Waging Nonviolence, *How Gen Z movements share tactics and challenges* (Jan 2026): [wagingnonviolence.org](https://wagingnonviolence.org/2026/01/how-gen-z-movements-shared-tactics-and-challenges/) |
| `nepal_harvard_three_part_analysis.docx` | Harvard T.H. Chan School of Public Health, Atrocity Prevention Lab, *The 2025 Gen Z Uprising in Nepal: A Three-Part Analysis* (Part 1): [hsph.harvard.edu](https://hsph.harvard.edu/atrocity-prevention-lab/news/the-2025-gen-z-uprising-in-nepal-a-three-part-analysis) |
| `nepal_hrw_world_report_2026.docx` | Human Rights Watch, *World Report 2026: Nepal*: [hrw.org](https://www.hrw.org/world-report/2026/country-chapters/nepal) |
| `nepal_globalvoices_explained.docx` | Supriya Thapa, *Nepal's youth uprising explained: Decades of corruption reach a tipping point*, Global Voices (Oct 2025): [globalvoices.org](https://globalvoices.org/2025/10/14/nepals-youth-uprising-explained-decades-of-corruption-reach-a-tipping-point/) |
| `kenya_afsc_genz_uprising_brief.pdf` | American Friends Service Committee, *GenZ Uprising in Kenya*, policy brief (Nov 2025): [afsc.org](https://afsc.org/sites/default/files/2025-12/genz-uprising-in-kenya.pdf) |
| `indonesia_iseas_meme_generation_2026.pdf` | Yatun Sastramidjaja, *Meme Generation Fights Militarization: Youth Protest in Prabowo's Indonesia*, Trends in Southeast Asia 21/2026, ISEAS – Yusof Ishak Institute: [iseas.edu.sg](https://www.iseas.edu.sg/wp-content/uploads/2026/08/TRS21_26.pdf) |
| `morocco_carnegie_genz212_uprising.txt` | Yasmine Zarhloule, *Understanding Morocco's GenZ Uprising*, Carnegie Middle East Center, Diwan (Oct 2025): [carnegieendowment.org](https://carnegieendowment.org/middle-east/diwan/2025/10/moroccos-genz-uprising?lang=en) |
| `madagascar_swp_genz_regime_change.txt` | SWP Berlin, *Gen Z, Digital Activism, and Regime Change in Madagascar*, MTA Spotlight 61 (Oct 2025): [swp-berlin.org](https://www.swp-berlin.org/en/publication/mta-spotlight-61-gen-z-digital-activism-and-regime-change-in-madagascar) |
| `kenya_lo_finance_bill_brief.docx` | *Gen Z led rejection of Finance Bill 2024 in Kenya*, brief published by LO Norway (Norwegian Confederation of Trade Unions): [lo.no](https://www.lo.no/globalassets/internasjonalt/solidaritetsarbeid/brief-nationwide-demonstrations-kenya-reuben.docx) |
| `bangladesh_prothomalo_ohchr_report.docx` | Prothom Alo English, *UN finds serious human rights violations against Sheikh Hasina*, on the OHCHR fact-finding report on the July–August 2024 protests (Feb 2025): [en.prothomalo.com](https://en.prothomalo.com/bangladesh/bvzm78ndap) |

Wikipedia text loaded at run time is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## License

The code in this repository (the `.py` files, `QA.ipynb`, and the documentation) is released under the
[MIT License](LICENSE).

The MIT License does **not** cover the documents in `data/genz_docs/`. They remain the property of their
authors and publishers (see [Data sources](#data-sources)), and the license terms set by those owners
apply. Wikipedia text loaded at run time is under CC BY-SA 4.0.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` (e.g. `langchain_chroma`) | You're in the wrong environment: `conda activate QA` |
| `GOOGLE_API_KEY not found` | Add the key to `.env` in the project folder |
| `429 RESOURCE_EXHAUSTED` / `503 UNAVAILABLE` | Gemini quota used up or model overloaded: wait, or try later |
| `Web: could not download ... (HTTPError)` | The site blocks automated downloads; it is skipped |
| `429 Too Many Requests` from Wikipedia | Handled automatically (the loader waits and retries) |
| Notebook sections disappear after editing | VS Code saved an older copy over the file: when it says the file changed on disk, reload instead of overwriting |
| VS Code: "Import could not be resolved" | Select the interpreter `miniconda3/envs/QA` (command palette → *Python: Select Interpreter*) |
