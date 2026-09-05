# Architecture Review: rag-chroma — Scalability & Design Assessment

**Stack as built**: FastAPI backend + Streamlit frontend, ChromaDB (local persistent/on-disk) for vectors, PostgreSQL for relational data (users/conversations/documents/shares), Google Gemini (`gemini-3-flash-preview`) for generation, `sentence-transformers/all-MiniLM-L6-v2` for embeddings, JWT auth, Docker Compose for orchestration.

## Score: 62 / 100

**Rationale**: The relational schema, auth flow, permission model, and multi-tenant document filtering are solidly designed — this is well beyond a toy prototype. It loses significant points on: the single-host embedded-Chroma architecture (the main scale blocker), a real cross-datastore consistency gap on ingest, no retries/timeouts around external calls, no structured logging/observability, no enforceable automated test suite or CI, and dependency-management drift across three overlapping manifests. None of these are hard to fix individually, but collectively they mean the project is functionally solid for a single-user/demo deployment and not yet ready to run at scale or in a team/production setting without the changes below.

---

## 1. Architectural choices — what's reasonable, what isn't

| Choice | Verdict | Discussion |
|---|---|---|
| FastAPI, sync `def` routes | **Good** | Routes do blocking DB/embedding/LLM calls; FastAPI runs sync handlers in a threadpool, so this is the *correct* choice, not an oversight. Don't "fix" this to `async def` without also making the DB/embedding/LLM calls actually async — that would be a regression. |
| ChromaDB in `PersistentClient` (embedded, on-disk) mode | **Flaw at scale** | Chroma embedded mode ties the vector index to one host's filesystem (bind-mounted `./data/vector_store`). It cannot be shared across replicas, has no built-in replication/HA, and every backend pod must mount the same volume — this is the single biggest blocker to horizontal scaling. For scale, either run **Chroma in client/server mode** (a dedicated Chroma server pods talk to over the network) or migrate to a managed/clustered vector store (pgvector inside the existing Postgres, Qdrant, Weaviate, or a hosted service). Given you already run Postgres, **pgvector** is worth strong consideration — one fewer moving part, transactional consistency with your relational data (see below), and one system to operate/scale/back up instead of two. |
| Postgres for relational metadata | **Good** | Correct choice for users/conversations/sharing/ACLs — relational integrity, joins, and the `UNION`-based `accessible_doc_ids()` permission query are well suited to SQL. |
| Two independent datastores (Postgres + Chroma) with no cross-system transaction | **Flaw** | Ingestion writes a `Document` row to Postgres *and* chunks to Chroma as two separate, non-atomic operations. On failure, only the Postgres side rolls back; Chroma can be left with orphaned vectors, or vice versa (commit-then-crash). This is a direct consequence of splitting metadata and vectors across two engines — another reason pgvector (single engine, single transaction) is attractive here, or alternatively adopt a saga/compensation step (mark `Document.status`, reconcile/cleanup orphans on startup or via a periodic job) if you keep Chroma. |
| Embedding model + Chroma client as module-level singletons in `app.py` | **Flaw at scale** | Fine for a single `uvicorn` worker. With multiple workers/replicas, each process loads its own full copy of the ~90MB sentence-transformer model into memory — wasteful, and doesn't amortize. At real scale you'd want a **dedicated embedding service** (or a request-batching layer) so the model is loaded once and shared, and app instances become stateless/horizontally scalable. |
| JWT auth, no refresh tokens, no revocation | **Acceptable for now, gap at scale** | 24h token TTL with no refresh flow means users get logged out abruptly; no revocation list means a compromised token can't be invalidated before expiry. Fine for an MVP; add refresh tokens + a revocation/blocklist (e.g., short-lived access token + Redis-backed refresh) before handling real user accounts at scale. |
| Same Docker image for backend and frontend (Streamlit) | **Flaw** | The frontend image unnecessarily carries torch, sentence-transformers, psycopg2, build-essential — none of which Streamlit needs. Bloats build time, image size, and attack surface. Split into two Dockerfiles/images (or multi-stage build with separate final stages). |
| Migrations run via `alembic upgrade head` inside the app container's own `CMD` | **Flaw at scale** | With more than one backend replica starting concurrently, they'll race on running migrations. Should be a separate one-shot init job/container (k8s Job, or a Compose `command` override run once) decoupled from the app's normal startup. |
| Dependency management split across `requirements.txt`, `requirements-manual.txt`, `pyproject.toml`+`uv.lock` | **Flaw** | Two independent toolchains (pip for Docker/prod on Python 3.13, uv for local/notebook dev on Python ≥3.14) with drift between them (e.g. `faiss-cpu` and `passlib` listed but unused; `pyproject.toml`'s script entry point points at a nonexistent module). No single source of truth — a real risk for reproducibility and onboarding. |

---

## 2. Concrete flaws found (by severity)

### Correctness / data-integrity
- `src/ingest.py`: Postgres and Chroma writes aren't transactionally linked — a failure after the Chroma write but before the Postgres commit (or vice versa) leaves orphaned data with no reconciliation.
- `ingest_base.py` is not idempotent — re-running it duplicates all "base" documents (no upsert/dedup by filename or hash).
- `src/embedding.py`: `get_embedding_dimensions()` calls a method that doesn't exist on `SentenceTransformer` (should be `get_sentence_embedding_dimension()`); currently unused so it hasn't crashed, but it's a live landmine.
- `src/data_loader.py`: the heuristic that drops "probable non-prose" pages (`\n` count vs. length) is crude and can silently discard valid content with no logging of what was dropped or why.

### Reliability
- No retries/timeouts/circuit-breakers around the Gemini API call (`src/generation.py`) or Chroma calls (`src/vector_store.py`). A transient provider hiccup or rate limit surfaces as a raw unhandled exception → 500, with no backoff.
- `streamlit_app.py` has no timeout on most `requests` calls (login/register/list endpoints) — a stalled backend hangs the UI indefinitely.
- File upload size check (`MAX_UPLOAD_MB`) relies on `UploadFile.size`, which can be `None` for chunked uploads without a `Content-Length` header — the guard can be bypassed.

### Observability
- No `logging` module usage anywhere — `print()` statements in `src/search.py`, ingestion scripts. No request/error logging middleware, no structured logs, nothing to feed into aggregation (ELK/Datadog/etc.) at scale.
- No metrics/tracing (latency of embedding, retrieval, LLM calls are all invisible).

### Testing
- `tests/` are not real automated tests: no `pytest` dependency declared anywhere, test files instantiate live DB sessions and the embedding model at *import time*, require a real `GEMINI_API_KEY` to even collect, and contain zero `assert` statements — they're manual smoke scripts, not a CI-enforceable suite. There is no CI configuration in the repo at all.

### Hygiene / dead code
- `create_tables.py` fully commented out (dead file; Alembic is the real path).
- `src/__init__.py` has leftover boilerplate from a differently-named project (`rag-krish-naik`).
- `pyproject.toml`'s console-script entry point references a nonexistent module.
- `data/vector_store/` has a stray duplicate `chroma 2.sqlite3` file.
- `data/` (including the live Chroma DB and sample PDFs) is not in `.gitignore` — first `git add -A` in this not-yet-committed repo would check in binary index files.
- `.env` on disk has real-looking secrets (Gemini API key, JWT secret, Postgres password). Correctly excluded from git/Docker, but worth rotating and moving to a real secrets manager (Vault, AWS/GCP secrets, Doppler) before any shared/production deployment — plaintext `.env` on a laptop is fine for solo dev, not for a team or prod host.

### API design
- No pagination on `GET /documents` or `GET /conversations` — will degrade as data grows.
- No CORS middleware — fine while only the Python `requests`-based Streamlit app calls it, but blocks any future browser-JS client.
- No rate limiting on any endpoint (auth endpoints especially — brute-force risk on `/auth/login`).
- All ~20 endpoints live in one flat `app.py` with no routers — manageable now, will get unwieldy as the API grows; consider `APIRouter` modules per domain (auth, documents, conversations) as it scales.

---

## 3. Recommended priority order

1. **Data-layer**: evaluate pgvector-in-Postgres vs. Chroma-server-mode to remove the dual-datastore consistency gap and the single-host bind-mount blocker — this is the change with the highest leverage for "deploy at scale."
2. **Reliability**: add retries/timeouts around Gemini + vector-store calls; fix the upload-size bypass; decouple migrations from app startup into a one-shot job.
3. **Observability**: replace `print()` with `logging`, add request logging middleware, add basic metrics.
4. **Testing/CI**: introduce real `pytest` with mocks for DB/embedding/LLM, add a CI workflow.
5. **Cleanup**: consolidate dependency management to one toolchain, remove dead code (`create_tables.py`, stale `__init__.py`, broken script entry point, duplicate sqlite file), fix `.gitignore` for `data/`.
6. **Horizontal scaling**: split backend/frontend Docker images, extract the embedding model into its own service if/when replica count grows enough for duplicated model memory to matter.
