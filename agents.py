"""Supervisor + subagents that answer questions about the Gen Z protests with Google Gemini.

    supervisor ──► documents_agent  (searches the Chroma vector store of your files)
               ├─► wikipedia_agent  (searches and reads Wikipedia)
               └─► web_agent        (searches the web and reads pages)

Each agent is a Gemini chat with tools (automatic function calling): Gemini decides which tool to
call, the SDK runs the Python function and sends the result back, until Gemini writes its answer.
The supervisor's tools are the subagents; each subagent's tools are its search functions.
.
"""

import functools
import os
from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langsmith import traceable, wrappers

from document_loader import load_web_pages, load_wikipedia, search_web, search_wikipedia
from vector_store import source_filter

load_dotenv(Path(__file__).with_name(".env"))

# Tried in order: if a model is overloaded (503) or rate-limited (429), the next one is used.
MODELS = ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
MAX_TOOL_CALLS = {"supervisor": 6, "subagent": 8}
MAX_HISTORY_MESSAGES = 6  # get_chat_history gives the supervisor the last 3 question/answer pairs



def _cite(doc: Document) -> str:
    """Short source label for a chunk, e.g. 'amnesty.pdf, page 4' or a URL."""
    m = doc.metadata
    label = m.get("source", "unknown")
    if "page" in m:
        label += f", page {m['page']}"
    if m.get("url") and m["url"] != m.get("source"):
        label += f" ({m['url']})"
    return label


# ---------- prompts ----------

SOURCES = ("documents", "wikipedia", "web")
SUBAGENT_DESCRIPTIONS = {
    "documents": "- documents_agent: a curated library of reports and analyses (Amnesty International, Human "
                 "Rights Watch, Carnegie, ISAS, Journal of Democracy, CFR and more). Ask it first for most questions.",
    "wikipedia": "- wikipedia_agent: Wikipedia, for background, timelines and context.",
    "web": "- web_agent: live web search, for recent events or anything the others don't cover.",
}

SUPERVISOR_PROMPT = """You answer questions about the Gen Z protests and youth uprisings (Nepal 2025, \
Kenya, Bangladesh, Madagascar, Morocco, Indonesia and others). You don't search yourself: you delegate \
to the specialist subagents below and combine what they report. These are your only sources.

{subagents}

You don't see earlier messages unless you ask. If the question may be a follow-up (it uses words like \
"it", "they", "them", "that", "there"; says "what about…", "and in…", "why?"; lacks a subject, like \
"How many died?"; or asks to expand an earlier answer), first call get_chat_history to see the \
conversation. Don't call it for questions that are complete on their own.

Ask a subagent a specific, self-contained question. Subagents never see the conversation, so for a \
follow-up spell out what it refers to (e.g. "Who resigned because of the 2025 Nepal Gen Z protests?"). \
Ask several when the question needs it, but not for \
simple questions that one source answers well.

In your final answer: be direct and factual; say where each key fact comes from (file name and page, \
or URL); when sources disagree (for example on death tolls), give each figure with its source rather \
than picking one; and if the sources don't answer the question, say so plainly instead of answering \
from your own knowledge."""

SUBAGENT_RULES = """Search until you can answer, then reply with a concise answer to the question you \
were given. After each fact, name its source exactly as the tool gave it (file name and page, or URL). \
Use only what the tools return, not your own knowledge. If you find nothing relevant, say so plainly."""

DOCUMENTS_PROMPT = ("You find answers in a library of reports and articles on the Gen Z protests, using "
                    "search_documents. Try 2-3 different phrasings if the first search misses.\n\n" + SUBAGENT_RULES)
WIKIPEDIA_PROMPT = ("You answer from Wikipedia: find articles with wikipedia_search, then read the most "
                    "relevant ones with wikipedia_read.\n\n" + SUBAGENT_RULES)
WEB_PROMPT = ("You answer from the web: search with web_search, then read the most relevant, reputable "
              "pages with web_read. Many sites block downloads; if one fails, try another result.\n\n" + SUBAGENT_RULES)


class GenZQAAgents:
    """A supervisor agent that delegates to documents, Wikipedia and web subagents.

    Usage:
        agents = GenZQAAgents(vector_store)                         # all three subagents
        agents = GenZQAAgents(vector_store, sources=["documents"])  # documents only: no Wikipedia, no web
        answer = agents.ask("Why did the Nepal protests start?")
        agents.ask("Who resigned?", chat_history=[{"role": "user", "content": "Why did the Nepal protests start?"},
                                                  {"role": "assistant", "content": answer}])
    """

    def __init__(self, vector_store: Chroma, client: genai.Client | None = None,
                 models: list[str] = MODELS, sources: list[str] = SOURCES, verbose: bool = True,
                 log: Callable[[str], None] = print):
        unknown = set(sources) - set(SOURCES)
        if unknown or not sources:
            raise ValueError(f"sources must be a non-empty subset of {SOURCES}, got {list(sources)}")
        self.sources = [s for s in SOURCES if s in sources]
        if client is None and not os.getenv("GOOGLE_API_KEY"):
            raise RuntimeError("GOOGLE_API_KEY not found: add it to .env or the environment")
        # The SDK retries temporary errors (overload, rate limits) a few times with backoff.
        self.client = client or genai.Client(http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=4)))
        # LangSmith: record each Gemini call (only sends anything when LANGSMITH_TRACING=true in .env).
        if os.getenv("LANGSMITH_TRACING", "").lower() == "true":
            self.client = wrappers.wrap_gemini(self.client)
        self.models = list(models)
        self.verbose = verbose
        self.log = log  # where step messages go when verbose (print by default; the Streamlit app shows them)
        self.vector_store = vector_store
        self.documents_tools = [self._logged("documents_agent", self._make_search_documents())]
        self.wikipedia_tools = [self._logged("wikipedia_agent", f) for f in self._make_wikipedia_tools()]
        self.web_tools = [self._logged("web_agent", f) for f in self._make_web_tools()]
        # The supervisor only gets (and only hears about) the enabled subagents.
        self.supervisor_tools = [self._logged("supervisor", f) for f in self._make_subagent_tools()
                                 if f.__name__.removesuffix("_agent") in self.sources]
        self.get_chat_history_tool = self._logged("supervisor", self._make_get_chat_history())
        self._chat_history: list[dict] = []
        self.used_history = False
        self.supervisor_prompt = SUPERVISOR_PROMPT.format(
            subagents="\n".join(SUBAGENT_DESCRIPTIONS[s] for s in self.sources))

    # ----- running one agent -----

    def _logged(self, agent: str, fn):
        """Wrap a tool so each call is printed (in verbose mode) and traced in LangSmith.
        Keeps its signature and docstring (Gemini reads them to know how to call the tool)."""
        traced = traceable(run_type="tool", name=fn.__name__)(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if self.verbose:
                shown = ", ".join([repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()])
                self.log(f"[{agent}]   -> {fn.__name__}({shown})")
            try:
                return traced(*args, **kwargs)
            except Exception as e:  # report the failure to the model instead of crashing the run
                return f"Error: {fn.__name__} failed ({e.__class__.__name__}: {e})"
        return wrapper

    def _run(self, name: str, system: str, tools: list, question: str, max_calls: int) -> str:
        """Run one agent until it answers, trying the next model if one is overloaded."""
        return traceable(run_type="chain", name=name)(self._run_agent)(name, system, tools, question, max_calls)

    def _run_agent(self, name: str, system: str, tools: list, question: str, max_calls: int) -> str:
        if self.verbose:
            self.log(f"[{name}] {question}")
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            tools=tools or None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=max_calls)
            if tools else None,
        )
        last_error = None
        for model in list(self.models):
            try:
                response = self.client.chats.create(model=model, config=config).send_message(question)
            except errors.APIError as e:
                if e.code in (429, 500, 503):  # overloaded / rate-limited: try the next model
                    if self.verbose:
                        self.log(f"[{name}]   {model} unavailable ({e.code}), trying the next model")
                    last_error = e
                    continue
                raise
            # Remember the model that worked: later calls start with it instead of retrying the busy ones.
            if self.models[0] != model:
                self.models.remove(model)
                self.models.insert(0, model)
            text = (response.text or "").strip()
            return text or f"{name} stopped without a text answer."
        raise RuntimeError(f"All models unavailable for {name}: {last_error}")

    @traceable(run_type="chain", name="GenZQAAgents.ask")
    def ask(self, question: str, chat_history: list[dict] | None = None) -> str:
        """Answer a question: the supervisor delegates to subagents and writes the final answer.

        chat_history: earlier messages as [{"role": "user" | "assistant", "content": "..."}], so
        follow-up questions work. The supervisor reads it only if it calls its get_chat_history tool;
        subagents never see it. Afterwards self.used_history says whether it was read.
        """
        # The supervisor decides: the history is only read if it calls get_chat_history.
        self._chat_history = (chat_history or [])[-MAX_HISTORY_MESSAGES:]
        self.used_history = False
        tools = self.supervisor_tools + ([self.get_chat_history_tool] if self._chat_history else [])
        answer = self._run("supervisor", self.supervisor_prompt, tools, question, MAX_TOOL_CALLS["supervisor"])
        if self.verbose and self._chat_history and not self.used_history:
            self.log("[supervisor]   (chat history not needed)")
        return answer

    def _make_get_chat_history(self):
        def get_chat_history() -> str:
            """Return the earlier messages of this conversation (the last few questions and answers).
            Call it only when the question may refer to them, e.g. "it", "they", "what about…"."""
            self.used_history = True
            if not self._chat_history:
                return "No earlier messages."
            return "\n\n".join(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                               for m in self._chat_history)
        return get_chat_history

    # ----- supervisor's tools: the subagents -----

    def _make_subagent_tools(self) -> list:
        agents = self

        def documents_agent(question: str) -> str:
            """Ask the documents subagent, which searches a curated library of reports and analyses
            on the Gen Z protests (Amnesty International, Human Rights Watch, Carnegie, ISAS,
            Journal of Democracy, CFR, Harvard and more). Best first source for most questions.

            Args:
                question: A specific, self-contained question for the subagent.
            """
            return agents._run("documents_agent", DOCUMENTS_PROMPT, agents.documents_tools, question,
                               MAX_TOOL_CALLS["subagent"])

        def wikipedia_agent(question: str) -> str:
            """Ask the Wikipedia subagent, which searches and reads Wikipedia articles.
            Good for background, timelines, and context on people, places and past events.

            Args:
                question: A specific, self-contained question for the subagent.
            """
            return agents._run("wikipedia_agent", WIKIPEDIA_PROMPT, agents.wikipedia_tools, question,
                               MAX_TOOL_CALLS["subagent"])

        def web_agent(question: str) -> str:
            """Ask the web subagent, which runs live web searches and reads the pages it finds.
            Use for recent events or topics the documents and Wikipedia don't cover.

            Args:
                question: A specific, self-contained question for the subagent.
            """
            return agents._run("web_agent", WEB_PROMPT, agents.web_tools, question, MAX_TOOL_CALLS["subagent"])

        return [documents_agent, wikipedia_agent, web_agent]

    # ----- subagents' tools -----

    def _make_search_documents(self):
        store = self.vector_store
        # The store can also hold Wikipedia and web chunks; leave them out when that source is disabled.
        where = source_filter(self.sources)

        def search_documents(query: str) -> str:
            """Semantic search over the document library. Returns the 6 most relevant passages,
            each labelled with its source file (and page for PDFs).

            Args:
                query: What to look for, in natural language.
            """
            hits = store.similarity_search(query, k=6, filter=where)
            if not hits:
                return "No matching passages."
            return "\n\n---\n\n".join(f"[{i}] Source: {_cite(d)}\n{d.page_content}"
                                      for i, d in enumerate(hits, 1))
        return search_documents

    def _make_wikipedia_tools(self) -> list:
        def wikipedia_search(query: str) -> str:
            """Search Wikipedia and return the titles of the best-matching articles.

            Args:
                query: Search terms.
            """
            titles = search_wikipedia(query, limit=8)
            return "\n".join(titles) if titles else "No articles found."

        def wikipedia_read(title: str) -> str:
            """Read the full text of a Wikipedia article.

            Args:
                title: Exact article title, as returned by wikipedia_search.
            """
            docs = load_wikipedia(title)
            if not docs:
                return f"No Wikipedia article titled {title!r}."
            return f"Source: {docs[0].metadata['url']}\n\n{docs[0].page_content}"

        return [wikipedia_search, wikipedia_read]

    def _make_web_tools(self) -> list:
        def web_search(query: str) -> str:
            """Search the web (DuckDuckGo). Returns titles, URLs and short snippets.

            Args:
                query: Search terms.
            """
            results = search_web(query, max_results=8)
            if not results:
                return "No results (the search may be rate-limited; try again or rephrase)."
            return "\n\n".join(f"{r['title']}\n{r['url']}\n{r['snippet']}" for r in results)

        def web_read(url: str) -> str:
            """Download a web page (or PDF) and return its main text.

            Args:
                url: Full URL from web_search results.
            """
            docs = load_web_pages(url)
            if not docs:
                return f"Could not read {url} (blocked, failed, or almost no text). Try another result."
            return f"Source: {url}\n\n" + "\n\n".join(d.page_content for d in docs)

        return [web_search, web_read]
