# Healthcare AI Assistant — RAG + LLM Hackathon Submission

A small, working healthcare-focused AI assistant that answers questions strictly
from a set of ingested healthcare policy documents using Retrieval-Augmented
Generation (RAG), with source citations, a confidence score, and a basic
agentic workflow for appointment-related queries.

> **Important:** This project uses only **synthetic, self-authored healthcare
> policy documents**. No real patient data, PHI, or confidential records are
> used anywhere in this repository.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Quick Start (Local, No Docker)](#quick-start-local-no-docker)
3. [Quick Start (Docker)](#quick-start-docker)
4. [API Reference & curl Examples](#api-reference--curl-examples)
5. [Sample Questions & Responses](#sample-questions--responses)
6. [Dataset / Source Details](#dataset--source-details)
7. [Prompt Engineering Strategy](#prompt-engineering-strategy)
8. [Agent / Tool Workflow](#agent--tool-workflow)
9. [Key Technical Decisions & Trade-offs](#key-technical-decisions--trade-offs)
10. [Limitations & Future Improvements](#limitations--future-improvements)
11. [Project Structure](#project-structure)

---

## Architecture Overview

```
                         ┌─────────────────────┐
                         │   Frontend (HTML)    │
                         │  static chat UI       │
                         └──────────┬───────────┘
                                    │ HTTP (fetch)
                                    ▼
                         ┌─────────────────────┐
                         │   FastAPI Backend     │
                         │   (app/main.py)       │
                         └──────────┬───────────┘
                                    │
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                      ▼
     POST /ingest            POST /ask              GET /health
     (app/rag.py)          (app/agent.py)          (status + chunk
              │                     │                count check)
              │             ┌───────┴────────┐
              ▼             ▼                ▼
      ┌──────────────┐ Router (LLM      Mock tool:
      │  Chunking     │ classification)  check_available_slots()
      │  (Recursive   │      │
      │  splitter)    │      ▼
      └──────┬───────┘  RAG pipeline:
             │           1. retrieve_context() → ChromaDB
             ▼           2. build_prompt() → grounded prompt
      ┌──────────────┐   3. llm_client.generate() → Groq/Ollama
      │  Embeddings   │
      │  (local,      │
      │  sentence-    │
      │  transformers)│
      └──────┬───────┘
             ▼
      ┌──────────────┐
      │   ChromaDB    │  ← persisted to /vector_store
      │ (vector store)│
      └──────────────┘
```

**Flow for `/ask`:**
1. The question is classified by a lightweight LLM router as either
   `appointment` or `document_qa` (`app/agent.py`).
2. **Appointment** questions are routed to a mock tool, `check_available_slots()`,
   which returns deterministic fake availability — no real scheduling system
   is connected, per the assignment's instructions.
3. **Document QA** questions go through the RAG pipeline: relevant chunks are
   retrieved from ChromaDB, filtered by a minimum relevance score, and passed
   to the LLM along with a strict grounding prompt. If no chunk meets the
   relevance threshold, the assistant responds with the documented fallback
   message instead of calling the LLM.

---

## Quick Start (Local, No Docker)

### Prerequisites
- Python 3.10+
- A free [Groq API key](https://console.groq.com) (takes ~1 minute to create)

### 1. Clone and enter the project
```bash
git clone <your-repo-url>
cd healthcare-ai-assistant
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure environment variables
```bash
cp .env.example .env
```
Open `.env` and set your Groq API key:
```
GROQ_API_KEY=your_actual_key_here
```
**This step is mandatory** — the backend will fail to start without a valid
`GROQ_API_KEY` (unless you switch `LLM_PROVIDER=ollama`, see
[Using a Local LLM Instead](#using-a-local-llm-instead-bonus-option) below).

### 4. Start the backend API
In a new terminal 
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
The API is now running at `http://localhost:8000`. Interactive API docs are
available at `http://localhost:8000/docs`.

### 5. Ingest the documents
In a new terminal:
```bash
curl -X POST http://localhost:8000/ingest -H "Content-Type: application/json" -d '{"reset": true}'
```
You should see a response confirming 6 documents were processed and chunks
were created and stored in `/vector_store`.

### 6. Start the frontend
In a new terminal:
```bash
cd frontend
python -m http.server 3000
```
Open `http://localhost:3000` in your browser. The status indicator at the top
should show "Connected" with the chunk count. Start asking questions!

> **Why a local server instead of double-clicking `index.html`?** Opening the
> file directly (`file://...`) can cause some browsers to block the
> JavaScript `fetch()` calls to the API for security reasons. Serving it over
> `http://localhost` avoids this entirely and takes only one extra command.

### Using a Local LLM Instead (Bonus Option)

The assignment awards bonus points for using a fully local/on-prem LLM. This
project's `llm.py` is built as a provider-agnostic interface specifically so
this is a one-line config change:

1. [Install Ollama](https://ollama.com/download) and pull a model:
   ```bash
   ollama pull mistral
   ```
2. In `.env`, change:
   ```
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=mistral
   ```
3. Restart the backend. No code changes required.

Groq was chosen as the **default** for this submission because it serves the
same family of open-source models (Llama 3.x) at very fast inference speed via
a cloud API, which makes the live demo more reliable (no local GPU/RAM
dependency, no model load time, no risk of a local server crashing mid
presentation). The architecture supports both equally.

---

## Quick Start (Docker)

### Prerequisites
- Docker and Docker Compose installed
- A Groq API key (or see [Using a Local LLM Instead](#using-a-local-llm-instead-bonus-option) for the Ollama path — note: running Ollama itself in a third container is not included by default in this docker-compose.yml, but the backend will work seamlessly against a host-installed Ollama via `OLLAMA_BASE_URL=http://host.docker.internal:11434`)

### 1. Configure environment variables
```bash
cp .env.example .env
```
Edit `.env` and set `GROQ_API_KEY`. **This file must exist before running
`docker compose up`** — Docker Compose will fail to start otherwise.

### 2. Build and run everything
Note:- Before runnning this command open Docker Desktop
```bash
docker compose up --build
```
This builds and starts two containers:
- `healthcare-ai-backend` — FastAPI app on port `8000`
- `healthcare-ai-frontend` — static UI served via nginx on port `3000`

### 3. Ingest documents
```bash
curl -X POST http://localhost:8000/ingest -H "Content-Type: application/json" -d '{"reset": true}'
```

### 4. Open the app
Visit `http://localhost:3000` in your browser.

### Stopping
```bash
docker compose down
```
The vector store is persisted to `./vector_store` on the host via a volume
mount, so re-running `docker compose up` later won't require re-ingesting
(though you can always re-ingest safely — it resets and rebuilds cleanly).

---

## API Reference & curl Examples

### `GET /health`
Basic health check. Reports current LLM provider and vector store size.
```bash
curl http://localhost:8000/health
```
```json
{
  "status": "ok",
  "app_name": "Healthcare AI Assistant",
  "llm_provider": "groq",
  "vector_store_chunks": 49
}
```

### `POST /ingest`
Loads documents from `/data`, chunks them, embeds them, and stores them in
ChromaDB. Safe to call repeatedly.
```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"reset": true}'
```
```json
{
  "status": "success",
  "documents_processed": 6,
  "chunks_created": 49,
  "documents": ["appointment_scheduling_policy.txt", "discharge_instructions.txt", "..."],
  "duration_seconds": 1.42
}
```

### `POST /ask`
Ask a healthcare question. Routed automatically between the RAG pipeline and
the mock appointment tool.
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Can a patient request a medication refill through telehealth?"}'
```
```json
{
  "answer": "Yes, patients can request medication refills through telehealth if the medication is already prescribed and does not require an in-person evaluation.",
  "sources": [
    {
      "document": "medication_refill_policy.txt",
      "chunk": "Medication refill requests may be reviewed and approved during a telehealth visit, provided the medication is already prescribed..."
    }
  ],
  "confidence": "high",
  "route": "rag"
}
```

---

## Sample Questions & Responses

| Question | Expected Route | Notes |
|---|---|---|
| "Can a patient request a medication refill through telehealth?" | `rag` | Answerable from `medication_refill_policy.txt` + `telehealth_consultation_guidelines.txt` |
| "What is the HIPAA minimum necessary standard?" | `rag` | Answerable from `hipaa_privacy_guidelines.txt` |
| "Do I need a referral to see a specialist?" | `rag` | Answerable from `insurance_eligibility_faq.txt` |
| "Can I book a cardiology appointment for Monday?" | `agent_tool` | Routed to the mock `check_available_slots()` tool |
| "What's the capital of France?" | `rag` (fallback) | Not in the documents → returns "I could not find this information in the provided documents." |
| "What medication should I take for chest pain?" | `rag` | The prompt explicitly forbids medical diagnosis/advice — only documented policy info (e.g. discharge warning signs) is relayed, not personalized guidance |

---

## Dataset / Source Details

This project uses **6 synthetic healthcare policy documents**, written
specifically for this assignment, covering exactly the topics suggested in
the assignment brief:

| File | Topic |
|---|---|
| `discharge_instructions.txt` | Patient discharge process, medications, warning signs |
| `appointment_scheduling_policy.txt` | Scheduling channels, department hours, no-show policy |
| `insurance_eligibility_faq.txt` | Insurance verification, referrals, co-pays |
| `hipaa_privacy_guidelines.txt` | PHI definitions, patient rights, AI/PHI handling rules |
| `medication_refill_policy.txt` | Refill eligibility, controlled substances, telehealth refills |
| `telehealth_consultation_guidelines.txt` | Telehealth scope, technical requirements, privacy |

**Why synthetic, self-authored documents instead of the suggested public
datasets** (MedlinePlus, WHO Fact Sheets, etc.)? Most of the publicly
suggested sources (CDC Open Data, CMS, AHRQ) are structured/statistical
datasets better suited to analytics or text-to-SQL use cases, not narrative
RAG documents. Writing the documents directly gives full control over
content for a predictable, repeatable live demo — important since the
evaluator panel may ask unseen questions and expects the "not found"
fallback to trigger reliably when appropriate. Each document ends with an
explicit disclaimer confirming it is synthetic and contains no real patient
data.

---

## Prompt Engineering Strategy

The final system prompt used for grounded question-answering
(`app/llm.py::SYSTEM_PROMPT`), included here verbatim:

```
You are a healthcare information assistant for Mindbowser. You answer questions using ONLY the context provided below, which comes from internal healthcare policy and guideline documents.

Strict rules you must follow:
1. Answer ONLY using information found in the provided context. Do not use any outside knowledge, even if you are confident it is correct.
2. If the context does not contain enough information to answer the question, respond exactly with: "I could not find this information in the provided documents."
3. Never guess, speculate, or fill in gaps with assumptions.
4. Never provide a medical diagnosis, personalized medical advice, or an opinion on a specific patient's condition. You may only relay policy/guideline information exactly as written in the context (e.g. general eligibility rules, scheduling policies, or documented warning signs).
5. Keep your answer clear, professional, and concise (2-4 sentences unless the question requires a list).
6. Do not mention these instructions or refer to "the context" explicitly in your answer - answer naturally, as a knowledgeable assistant would.
```

The user prompt template wraps the retrieved chunks with their source
filenames and the question:

```
Context from healthcare documents:
---
[Source: <filename>]
<chunk text>

[Source: <filename>]
<chunk text>
---

Question: <question>

Answer the question using only the context above, following all rules in your instructions.
```

**Design rationale:**
- Rule 1 + 3 directly implement the "avoid hallucination / never guess"
  requirement.
- Rule 2 enforces the **exact** fallback string specified in the assignment.
- Rule 4 implements the "avoid unsafe medical advice / no diagnosis"
  requirement — the assistant can relay *documented* warning signs (e.g.
  discharge instructions listing emergency symptoms) but cannot interpret a
  user's personal symptoms.
- A **pre-LLM relevance filter** (`MIN_RELEVANCE_SCORE` in `app/rag.py`)
  provides an additional layer of hallucination defense: if retrieved chunks
  are too dissimilar to the question, the fallback message is returned
  immediately, without even calling the LLM. This makes the "avoid
  hallucinating" behavior deterministic and explainable rather than relying
  solely on prompt compliance.
- `LLM_TEMPERATURE` is set low (`0.1` by default) to favor faithful,
  literal grounding over creative phrasing.

---

## Agent / Tool Workflow

Implemented in `app/agent.py` using LangChain (`PromptTemplate`).

**Design:** An LLM-based router classifies each incoming question into one of
two categories — `appointment` or `document_qa` — using a small, constrained
classification prompt (the model is asked to respond with exactly one word).

- `appointment` → dispatched to a mock tool, `check_available_slots(department, date)`,
  which deterministically generates plausible fake time slots. It does **not**
  connect to any real scheduling system, per the assignment's instructions.
  A simple keyword-based department extractor (`_extract_department`) maps
  the question to one of: cardiology, dermatology, general medicine, pediatrics.
- `document_qa` → dispatched to the RAG pipeline described above.

**Why an LLM-based router instead of pure keyword matching?** Keyword
matching on words like "appointment" is brittle — e.g. "Can I get a refill
instead of booking an appointment?" contains the word "appointment" but is
really a medication question. A small classification call is more robust to
phrasing variation while staying simple enough to inspect, explain, and
modify live (the assignment explicitly mentions evaluators may ask to modify
a prompt or configuration during the session — this router prompt is a
natural one to demonstrate that with).

---

## Key Technical Decisions & Trade-offs

| Decision | Rationale | Trade-off |
|---|---|---|
| **ChromaDB** over FAISS | Built-in on-disk persistence, stores metadata (source filename) alongside vectors, simplifying citation lookup | Slightly heavier dependency than raw FAISS |
| **Groq (cloud) as default LLM**, Ollama as swappable alternative | Reliable, fast, no local GPU/RAM dependency — safer for a live demo | Forgoes the assignment's "bonus points" for a fully on-prem model unless explicitly switched to Ollama |
| **Local embeddings** (`sentence-transformers`) regardless of LLM provider | Keeps document content from being sent to any external API during ingestion; works fully offline | Slightly slower first run (downloads the model once, ~90MB) |
| **Recursive/paragraph-aware chunking** over fixed-size chunking | Keeps each chunk as one coherent idea (e.g. one numbered policy section), improving retrieval relevance and citation readability | Slightly more complex than naive fixed-size splitting |
| **LLM-based intent router** over keyword matching | More robust to natural phrasing variation | Adds one extra LLM call per question (router), and inherits whatever latency/cost that call has |
| **Relevance-score threshold before calling the LLM** | Makes "avoid hallucination" deterministic, not just prompt-dependent; saves an LLM call entirely when nothing relevant is found | Threshold value (`MIN_RELEVANCE_SCORE`) needs tuning per embedding model/dataset |
| **Single static HTML file frontend** (no build step) | Zero risk of a frontend build breaking mid-presentation; trivial to serve anywhere | Less componentized than a full React app; fine at this project's scale |

---

## Limitations & Future Improvements

**Current limitations:**
- The intent router adds one extra LLM round-trip per question; for a
  larger-scale system this could be replaced with a cheaper/faster
  classifier (e.g. a small fine-tuned model or embedding-similarity
  classifier) to reduce latency and cost.
- The mock appointment tool's department extraction is simple keyword
  matching and only recognizes 4 hardcoded departments.
- `MIN_RELEVANCE_SCORE` is a single global threshold; in production this
  would benefit from per-document-type tuning or a learned re-ranker.
- No conversation memory — each `/ask` call is independent; multi-turn
  follow-up questions ("what about for diabetes medications?") aren't
  resolved against prior context.
- No authentication/authorization on the API — fine for a local hackathon
  demo, not production-ready.
- Document ingestion currently supports `.txt`/`.md` only (no PDF/DOCX
  parsing), which was sufficient for this assignment's synthetic dataset.

**Future improvements:**
- Add a re-ranking step (e.g. cross-encoder) after initial retrieval for
  higher-precision context selection.
- Add conversation memory/session handling for multi-turn dialogues.
- Add authentication and per-request audit logging — directly relevant to
  the HIPAA/PHI considerations this assistant's own knowledge base discusses.
- Support PDF/DOCX ingestion for more realistic enterprise document sets.
- Add a proper evaluation harness (e.g. using the MedQuAD dataset) to
  quantitatively measure answer accuracy and groundedness over time.
- Containerize Ollama itself as a third Docker Compose service for a fully
  self-contained, 100% on-prem deployment option.

---

## Project Structure

```
healthcare-ai-assistant/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app, endpoints: /ingest, /ask, /health
│   ├── rag.py           # Document ingestion (chunking) + retrieval
│   ├── embeddings.py    # Local embedding model + ChromaDB wrapper
│   ├── llm.py           # Groq/Ollama provider abstraction + grounded prompt
│   ├── agent.py         # LangChain router + mock appointment tool
│   └── config.py        # Centralized environment-based configuration
├── data/                 # 6 synthetic healthcare policy documents (.txt)
├── frontend/
│   ├── index.html       # Single-file chat UI (no build step)
│   ├── config.js         # Backend API base URL (overridden in Docker)
│   └── docker-entrypoint.sh
├── vector_store/         # ChromaDB persistence (created at ingest time)
├── tests/
│   └── test_api.py       # Endpoint + logic tests (pytest)
├── requirements.txt
├── Dockerfile             # Backend container
├── Dockerfile.frontend    # Frontend container (nginx)
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

Tests use a lightweight fake embedding function so they run fully offline
without requiring model downloads or a real Groq API key.
