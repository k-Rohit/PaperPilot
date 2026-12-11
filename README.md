# PaperPilot

*Agentic research assistant for arXiv papers.*

Ask questions about AI and ML and get cited answers from real papers. A scheduled job ingests new arXiv papers every weekday, parses the PDFs, chunks them and indexes them for hybrid search. A FastAPI service answers questions two ways: plain RAG, or a LangGraph agent that guards its scope, grades its own retrieved documents, rewrites the query when they're weak, and fetches fresh papers from arXiv when the corpus can't answer. Every quality change is measured by an eval suite and gated in CI, so a config tweak only ships if the numbers prove it helped.

Built as a hands-on learning project, following the [`jamwithai/production-agentic-rag-course`](https://github.com/jamwithai/production-agentic-rag-course) curriculum.

---

## Architecture

Three independent paths, each with its own entry point.

**Ingestion (write).** [`scripts/ingest_papers.py`](scripts/ingest_papers.py) runs on a GitHub Actions cron at 06:00 UTC on weekdays. It pulls the newest papers from the arXiv API, parses each PDF with Docling, stores the text and metadata in Postgres, splits it into section-aware chunks, and upserts dense + sparse vectors into Pinecone. Re-runs are idempotent — papers already stored are skipped.

**Serving (read).** One FastAPI process serves the API: `/api/v1/health`, `/api/v1/ask` (plain RAG), `/api/v1/agentic_ask` (the agent), `/api/v1/agentic_ask/stream` (the agent, streaming each step as Server-Sent Events) and `/api/v1/papers` (the ingested library). Services are built once at startup and injected into the routes. LangSmith traces every LLM call.

**Web app.** A Next.js app in [`web/`](web/) is the main UI: a landing page, a library of every ingested paper with search and category filters, a page per paper with its section outline, and a research chat that shows the agent's steps live (scope check, searches, grading, rewrites) while the answer streams in. It only talks to the HTTP API, so the vector store behind it can change without touching the UI. The original plain HTML chat is still served at `http://localhost:8000/`.

**Eval gate (CI).** A pull request that changes retrieval settings, a prompt or the agent runs the eval suite, logs the result to MLflow as a *challenger*, and compares it against the current *champion*. If it regressed, the PR fails. Details under [Evaluation](#evaluation).

### Inside the agent

The graph is checkpointed in Postgres per `thread_id`, so it remembers earlier turns. Each question moves through four stages:

1. **Understand.** A follow-up like *"which one came out first?"* is condensed into a standalone question. A guardrail LLM then scores how relevant the question is to ML research, and declines anything off-topic.
2. **Decide.** A router picks one of two tools: *retrieve* (answer from indexed papers) or *fetch live papers* (the user explicitly asked for something new from arXiv).
3. **Get papers.** Retrieval runs against Pinecone, and an LLM grades whether the chunks actually answer the question. If they don't, the query is rewritten and retrieval runs once more. If it still fails, the agent assumes the corpus lacks the answer: it translates the question into an arXiv query, downloads and indexes the new papers, and searches again — at most one live fetch per question.
4. **Answer** from the graded chunks, with citations.

The LLMs make decisions at fixed checkpoints; the control flow is written in code. That makes it a graph-based *workflow* rather than a free-running ReAct loop, which means the guardrail always runs, retries are capped, and each decision can be evaluated on its own.

**Why two PDF parsers.** Ingestion uses Docling — slow, but it recovers section structure. The agent's live-fetch path uses pypdfium2 instead: plain text, no ML models, about 0.5s for a 13-page paper. That keeps the API light and live fetches fast.

### Layout

Dependencies flow one way: entry points → agent → services → repositories → config. Services are built once at app startup and injected into routes; all database queries live in `PaperRepository`; every tunable lives in `src/config.py`.

---

## Tech stack

![Python](https://img.shields.io/badge/Python_3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)

![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=langgraph&logoColor=white)
![LangSmith](https://img.shields.io/badge/LangSmith-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge)
![Pinecone](https://img.shields.io/badge/Pinecone-000000?style=for-the-badge)

![Supabase](https://img.shields.io/badge/Supabase-3FCF8E?style=for-the-badge&logo=supabase&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)
![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-D71F00?style=for-the-badge&logo=sqlalchemy&logoColor=white)

![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![DeepEval](https://img.shields.io/badge/DeepEval-7C3AED?style=for-the-badge)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)

![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)

| Layer | Choice |
|---|---|
| Language | Python 3.12, `uv` for dependencies |
| API | FastAPI (lifespan services + typed dependency injection, SSE streaming) |
| Web UI | Next.js (App Router, TypeScript), Tailwind CSS, Motion for animation |
| Agent | LangGraph — StateGraph, ToolNode, conditional edges, 2 tools |
| LLM | OpenAI `gpt-4o-mini`, with structured Pydantic outputs |
| Embeddings | OpenAI `text-embedding-3-small` (1024 dims) |
| Search | Pinecone serverless — dense + `pinecone-sparse-english-v0`, α-weighted hybrid |
| Database | Supabase Postgres — papers + agent checkpoints (SQLAlchemy 2.0) |
| PDF parsing | Docling for ingestion, pypdfium2 for live fetch |
| Memory | `AsyncPostgresSaver`, keyed by `thread_id` |
| Tracing | LangSmith |
| Evaluation | DeepEval (LLM-as-judge) + 60 hand-labelled agent decision cases |
| Tracking | MLflow on DagsHub, with a pytest regression gate |
| CI | GitHub Actions — daily ingestion, eval gates on PRs |
| Chat UI | Vanilla HTML/CSS/JS, no framework, no build step |

---

## Setup

**You'll need:** Docker Desktop, [`uv`](https://docs.astral.sh/uv/getting-started/installation/), an OpenAI API key, a Pinecone API key, and a Postgres database (Supabase's free tier works).

**1. Install dependencies**

```bash
git clone https://github.com/k-Rohit/PaperPilot.git
cd PaperPilot
uv sync
```

**2. Create a `.env` file in the project root**

```bash
OPENAI_API_KEY=sk-...
PINECONE_API_KEY=...

# The same database in two URL formats (SQLAlchemy and the LangGraph checkpointer).
# On Supabase, use the Session pooler on port 5432 — not the Transaction pooler.
POSTGRES_DATABASE_URL=postgresql+psycopg2://<user>:<password>@<host>:5432/postgres
CHECKPOINT_DATABASE_URL=postgresql://<user>:<password>@<host>:5432/postgres

# Optional: LangSmith tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_pt_...
LANGCHAIN_PROJECT=paperpilot
```

**3. Fill the index with papers**

```bash
uv run python -m scripts.ingest_papers
```

This is the same script the daily cron runs. It takes a few minutes — Docling downloads about 1GB of models on first use.

**4. Run the API**

Postgres and Pinecone are both hosted, so there's no local infrastructure to start.

```bash
make api
```

The API is now on **http://localhost:8000** (`/docs` for the OpenAPI page).

**5. Run the web app**

You'll need Node.js 20.9 or newer. In a second terminal:

```bash
cd web
cp .env.example .env.local   # points the UI at http://localhost:8000
npm install
npm run dev                  # or: make web (from the project root)
```

Open **http://localhost:3000**:

| Page | What it shows |
|------|---------------|
| `/` | Landing page with live library stats and recently added papers |
| `/papers` | Every ingested paper: search, filter by arXiv category, paginate |
| `/papers/<arxiv_id>` | One paper: abstract, parsed section outline, PDF and arXiv links, "Ask about this paper" |
| `/chat` | Research chat. **Agent** mode streams each step of the LangGraph agent with its results; **Quick** mode is one-shot RAG. Chats are saved in the browser and resume the agent's memory on the server |

If the UI runs on another origin, add it to `cors_origins` in `src/config.py`. For a production build: `npm run build && npm start`.

The original single-page HTML chat is still at http://localhost:8000.

### Try it from the terminal

```bash
# Plain RAG — retrieve, then answer in one shot
curl -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"query": "what is multi-head attention?"}'

# The agent — thread_id is required, the graph is checkpointed per conversation
curl -X POST http://localhost:8000/api/v1/agentic_ask \
  -H 'Content-Type: application/json' \
  -d '{"query": "how does BERT differ from GPT?", "thread_id": "demo-1"}'

# The agent again, streaming each step as Server-Sent Events (-N turns off buffering)
curl -N -X POST http://localhost:8000/api/v1/agentic_ask/stream \
  -H 'Content-Type: application/json' \
  -d '{"query": "how does BERT differ from GPT?", "thread_id": "demo-2"}'

# The paper library
curl 'http://localhost:8000/api/v1/papers?q=transformer&category=cs.CL&limit=5'

# A follow-up in the SAME thread, condensed against the earlier turn
curl -X POST http://localhost:8000/api/v1/agentic_ask \
  -H 'Content-Type: application/json' \
  -d '{"query": "which one came out first?", "thread_id": "demo-1"}'
```

Other useful commands:

```bash
make start                                       # run the API in Docker instead
uv run python -m scripts.reindex_from_postgres   # rebuild Pinecone from Postgres
```

---

## Evaluation

Answers are graded by [DeepEval](https://github.com/confident-ai/deepeval) on a fixed set of **30 goldens** — questions and expected answers generated from real indexed chunks, then committed, so every run is scored on identical questions. Three retrieval metrics judge whether the right chunks came back; two generation metrics judge whether the answer is grounded in them and actually answers the question.

The agent gets the same five metrics **plus** its own decision evals. Good answers don't prove good decisions, so [`evals/agent_evals/decision_cases.json`](evals/agent_evals/decision_cases.json) holds **60 hand-labelled queries**, each tagged with the guardrail verdict and the tool that should be chosen. Half are deliberately adversarial: paper titles that read like pop culture, prompt injection, ML words in a non-research context, non-English phrasing. The hard subset is scored separately, so a prompt tweak that fixes easy cases while breaking adversarial ones shows up instead of averaging away.

### Current scores

| Metric | RAG (`/ask`) | Agent (`/agentic_ask`) |
|---|---|---|
| Contextual Recall | 0.992 | 0.992 |
| Contextual Precision | 0.921 | 0.922 |
| Contextual Relevancy | 0.811 | 0.817 |
| Faithfulness | 0.966 | 0.966 |
| Answer Relevancy | 0.976 | 0.972 |
| Guardrail accuracy | — | 0.983 *(59/60)* |
| Guardrail accuracy, hard subset | — | 0.958 *(23/24)* |
| Tool routing accuracy | — | 1.000 *(36/36)* |

The agent matches plain RAG on answer quality while adding scope control and routing — the extra machinery costs nothing measurable. Full per-question reports with the judge's reasoning are in [`evals/reports/`](evals/reports/).

### The regression gate

Every eval run is an MLflow run on [DagsHub](https://dagshub.com/k-Rohit/PaperPilot), logging every setting that can move a score, the metric means, and the graded dataset as an artifact. The two pipelines are tracked separately — `paperpilot-rag` and `paperpilot-agent` — and each has its own champion.

Scores wobble between identical runs, because the LLM generates and an LLM judge grades. Running the same config repeatedly measured that noise per metric: about 0.002 for retrieval metrics and 0.021 for Faithfulness, which is graded on generated text. Those standard deviations become the gate's tolerance, and the rule is **no real drop, and at least one real gain**:

| Test | Passes when |
|---|---|
| `test_regression.py` | no metric falls below `champion − 2 × noise` |
| `test_promotion.py` | at least one metric rises above `champion + 2 × noise` |

A change that only moves scores within noise is rejected, and so is one that trades one metric for another.

**The agent is gated on the same rule, over more metrics.** [`tests/test_agent_regression.py`](tests/test_agent_regression.py) and [`tests/test_agent_promotion.py`](tests/test_agent_promotion.py) read [`evals/thresholds_agent.json`](evals/thresholds_agent.json) and gate **8** metrics instead of 5 — the five judge metrics plus guardrail accuracy, guardrail accuracy on the hard subset, and tool-routing accuracy.

The decision metrics need a different tolerance. They're exact-match counts at temperature 0, so repeat runs barely move at all, and a tolerance near zero would fail the gate whenever a single labelled case flipped. Each one instead uses a floor of `1/n` — one case out of 60, 24 or 36 — so the gate absorbs ordinary wobble but still catches a real drop.

Three agent metrics are logged and deliberately **not** gated: `avg_retrieval_attempts`, `rewrite_rate` and `live_fetch_rate`. They diagnose *how* the agent reached its answer rather than whether the answer was good, so a change in them is information, not a failure. `pass_rate` is excluded for the opposite reason — it swung from 0.70 to 0.825 with no code change at all.

**In CI.** Two workflows run the sequence automatically, each on its own experiment:

| Workflow | Fires on a PR touching | Runs |
|---|---|---|
| [`eval_gate.yml`](.github/workflows/eval_gate.yml) | `src/config.py`, the RAG prompt | RAG eval → RAG gate → promote / reject |
| [`agent_eval_gate.yml`](.github/workflows/agent_eval_gate.yml) | `src/services/agents/**`, `evals/agent_evals/**`, `src/config.py` | agent eval → agent gate → promote / reject |

Each is serialized with its own `concurrency` group, because the steps rewrite shared stage tags. A rejected challenger fails the PR. Chunking changes aren't covered: CI doesn't rebuild the Pinecone index.

### Run it yourself

```bash
uv run python -m evals.data.generate_goldens    # once; review and commit the JSON
uv run python -m evals.evaluate_rag_app         # RAG eval   (~$0.77 in OpenAI calls)
uv run python -m evals.evaluate_agent           # agent eval (answers + decisions)

# The gate — swap in the agent test files to gate the agent instead
if uv run pytest tests/test_regression.py tests/test_promotion.py; then
    uv run python -m scripts.promote promote        # add `agent` for the agent pipeline
else
    uv run python -m scripts.promote reject
fi
```

---

## Credits

- [`jamwithai/production-agentic-rag-course`](https://github.com/jamwithai/production-agentic-rag-course) — the curriculum this repo follows.
- [`Himanshu-1703/llmops-rag-app`](https://github.com/Himanshu-1703/llmops-rag-app) — the reference for the champion/challenger gate.
- [Docling](https://github.com/DS4SD/docling) — IBM's structure-aware PDF parser.
- [Pinecone](https://www.pinecone.io/) — serverless hybrid vector search.
- [DeepEval](https://github.com/confident-ai/deepeval) — golden synthesis and LLM-as-judge metrics.
- [LangGraph](https://github.com/langchain-ai/langgraph) — agent graph, tool execution, checkpointing.
- [MLflow](https://mlflow.org/) on [DagsHub](https://dagshub.com/) — experiment tracking.
