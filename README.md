# 🔬 RAG Eval Platform

> A production-grade platform to evaluate any RAG (Retrieval-Augmented Generation) system across three evaluation frameworks — **RAGAS · G-Eval · DeepEval** — with a single API call.

---

## Why This Exists

Building a RAG system is straightforward. **Knowing whether it works** is hard.

Most RAG projects stop at "the model returned an answer." This platform asks the harder question:

```
Is the answer faithful to the source?        → RAGAS Faithfulness
Did we retrieve the right chunks?            → RAGAS Context Precision
Is the answer grounded — no hallucination?   → G-Eval Groundedness + DeepEval
Does the answer actually address the question? → RAGAS Relevancy + G-Eval Completeness
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAG Eval Platform                        │
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │  Ingestion   │    │  RAG Pipeline│    │ Evaluation Engine│  │
│  │              │    │              │    │                  │  │
│  │ PDF          │    │  Question    │    │ ┌──────────────┐ │  │
│  │ URL    ───→  │───→│     ↓        │───→│ │    RAGAS     │ │  │
│  │ Text         │    │  Retrieve    │    │ │ faithfulness │ │  │
│  │              │    │  (ChromaDB)  │    │ │ relevancy    │ │  │
│  └──────────────┘    │     ↓        │    │ │ precision    │ │  │
│                      │  Generate    │    │ │ recall       │ │  │
│  ┌──────────────┐    │  (LLM)       │    │ └──────────────┘ │  │
│  │  LLM Factory │    │     ↓        │    │ ┌──────────────┐ │  │
│  │              │    │   Answer     │    │ │    G-Eval    │ │  │
│  │ OpenAI  ───→ │    └──────────────┘    │ │ groundedness │ │  │
│  │ Anthropic    │                        │ │ conciseness  │ │  │
│  └──────────────┘    ┌──────────────┐    │ │ completeness │ │  │
│                      │  LangSmith   │    │ └──────────────┘ │  │
│                      │  (tracing)   │    │ ┌──────────────┐ │  │
│                      └──────────────┘    │ │   DeepEval   │ │  │
│                                          │ │ hallucination│ │  │
│                                          │ │ relevancy    │ │  │
│                                          │ └──────────────┘ │  │
│                                          │                  │  │
│                                          │  EvalReport      │  │
│                                          │  overall: 0.84   │  │
│                                          └──────────────────┘  │
│                                                                 │
│  FastAPI (/ingest · /ask · /evaluate)  +  Streamlit Dashboard  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Layer | Tool | Purpose |
|-------|------|---------|
| LLM | GPT-4o mini / Claude | Answer generation |
| LLM Framework | LangChain | Provider abstraction + LangSmith tracing |
| Vector Store | ChromaDB | Document chunk storage + similarity search |
| Embeddings | text-embedding-3-small | Chunk + query vectorization |
| Evaluation | RAGAS | RAG-specific metrics (4 metrics) |
| Evaluation | G-Eval (DeepEval) | Custom rubric scoring (3 rubrics) |
| Evaluation | DeepEval | Hallucination + relevancy detection |
| Observability | LangSmith | Token usage, cost, latency per call |
| API | FastAPI | REST endpoints |
| UI | Streamlit | 3-tab dashboard |
| Design | Factory Pattern | Pluggable LLM providers |
| Config | pydantic-settings | Typed, validated settings |

---

## Evaluation Frameworks Explained

### RAGAS — RAG-specific metrics
```
Faithfulness      → Is every claim in the answer supported by a retrieved chunk?
Answer Relevancy  → Does the answer actually address the question?
Context Precision → Were the retrieved chunks relevant to the question?
Context Recall    → Did we retrieve all chunks needed for a complete answer?
```

### G-Eval — Custom rubrics (LLM-as-judge)
```
Groundedness  → Is every factual claim traceable to the context?
Conciseness   → Does the answer avoid padding and repetition?
Completeness  → Does the answer cover all parts of the question?
```

### DeepEval — Hallucination detection
```
HallucinationMetric   → Did the answer contain claims not in the retrieved chunks?
AnswerRelevancyMetric → Is the answer relevant to the question asked?
```

---

## Evaluation Results

### Run 1 — Simple FAQ content (2 samples)

| Metric | Score | Status |
|--------|-------|--------|
| RAGAS Faithfulness | 1.0 | ✅ |
| RAGAS Answer Relevancy | 0.905 | ✅ |
| RAGAS Context Precision | 1.0 | ✅ |
| RAGAS Context Recall | 1.0 | ✅ |
| G-Eval Groundedness | 1.0 | ✅ |
| G-Eval Conciseness | 1.0 | ✅ |
| G-Eval Completeness | 1.0 | ✅ |
| DeepEval Hallucination | 0.0 | ✅ |
| DeepEval Relevancy | 1.0 | ✅ |
| **Overall** | **0.841** | ✅ |

### Run 2 — Mixed Wikipedia content (5 samples)

| Metric | Score | Status |
|--------|-------|--------|
| RAGAS Faithfulness | 0.8 | ✅ |
| RAGAS Answer Relevancy | 0.748 | ⚠️ |
| RAGAS Context Precision | 0.75 | ⚠️ |
| RAGAS Context Recall | 0.8 | ✅ |
| G-Eval Groundedness | 0.981 | ✅ |
| G-Eval Conciseness | 0.762 | ✅ |
| G-Eval Completeness | 0.794 | ✅ |
| DeepEval Hallucination | 0.25 | ⚠️ |
| DeepEval Relevancy | 0.8 | ✅ |
| **Overall** | **0.721** | ✅ |

### What the score drop tells us

```
Context Precision: 1.0 → 0.75
  Cause:  Mixing two Wikipedia articles on similar topics
          causes retrieval to pull tangentially related chunks
  Fix:    Separate ChromaDB collections per document topic
          or reduce chunk_size from 1000 → 500

Hallucination: 0.0 → 0.25
  Cause:  Wikipedia paragraphs are dense — model slightly
          paraphrases beyond exact chunk text
  Fix:    Add "quote exact words from context" to system prompt

Conclusion: RAG pipeline is solid (0.72+ on hard mixed content).
            Scores are a diagnostic tool, not a grade.
```

---

## Project Structure

```
rag-eval-platform/
├── src/rag_eval/
│   ├── llm/
│   │   ├── base.py              # Abstract BaseLLMClient interface
│   │   ├── factory.py           # LLMFactory — create by provider name
│   │   ├── openai_client.py     # OpenAI via LangChain
│   │   └── anthropic_client.py  # Anthropic (ready to activate)
│   ├── rag/
│   │   ├── ingestion.py         # PDF/URL/TEXT → split → embed → ChromaDB
│   │   └── pipeline.py          # Question → retrieve → generate → answer
│   ├── evaluation/
│   │   ├── ragas_evaluator.py   # RAGAS: faithfulness, relevancy, precision, recall
│   │   ├── geval_evaluator.py   # G-Eval: groundedness, conciseness, completeness
│   │   ├── deepeval_evaluator.py# DeepEval: hallucination + relevancy
│   │   └── engine.py            # Orchestrates all 3 → unified EvalReport
│   ├── api/
│   │   └── main.py              # FastAPI: /ingest /ask /evaluate
│   ├── ui/
│   │   └── app.py               # Streamlit: 3-tab dashboard
│   ├── config.py                # pydantic-settings — all config in one place
│   └── models.py                # Pydantic schemas for all inputs/outputs
├── datasets/
│   └── sample_qa.json           # Sample QA pairs for evaluation
├── .env.example
└── pyproject.toml
```

---

## Setup

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/rag-eval-platform
cd rag-eval-platform

# 2. Install dependencies
uv sync

# 3. Install package in editable mode
uv pip install -e .

# 4. Configure environment
cp .env.example .env
# Edit .env — add OPENAI_API_KEY and optionally LANGSMITH_API_KEY

# 5. Verify pipeline
uv run python -m rag_eval.smoke_test
```

---

## Running

```bash
# Terminal 1 — API server
uv run uvicorn rag_eval.api.main:app --reload --reload-dir src

# Terminal 2 — Streamlit UI
uv run streamlit run src/rag_eval/ui/app.py
```

- API docs: http://localhost:8000/docs
- UI: http://localhost:8501
- Traces: https://smith.langchain.com → rag-eval-platform project

---

## API Usage

### Ingest a document
```bash
# URL
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"source_type": "url", "content": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation"}'

# PDF
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"source_type": "pdf", "content": "C:/docs/report.pdf"}'

# Raw text
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"source_type": "text", "content": "Your FAQ or document text here..."}'
```

### Ask a question
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is retrieval-augmented generation?"}'
```

### Run evaluation
```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "samples": [
      {"question": "What is RAG?", "ground_truth": "RAG combines a language model with external memory."},
      {"question": "Why is RAG useful?", "ground_truth": "RAG allows models to access updated information without retraining."}
    ],
    "run_label": "baseline"
  }'
```

---

## Switching LLM Provider

Change one line in `.env` — zero code changes:

```bash
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-20250514
ANTHROPIC_API_KEY=sk-ant-...
```

The Factory pattern ensures the RAG pipeline and evaluation engine never know which provider is running underneath.

---

## Key Design Decisions

**Factory Pattern** — `pipeline.py` depends only on `BaseLLMClient`. Swapping OpenAI for Anthropic = change one `.env` value.

**Unified evaluation engine** — one call to `run_evaluation()` runs RAGAS + G-Eval + DeepEval and returns a single weighted score. No need to orchestrate 3 frameworks manually.

**Explicit LLM/embeddings for RAGAS** — RAGAS requires embeddings for answer relevancy scoring. We wrap LangChain objects in `LangchainLLMWrapper` and `LangchainEmbeddingsWrapper` to avoid the `embed_query` error.

**Evaluation as diagnostic** — scores are not pass/fail grades. Each metric points to a specific fix: low precision → tune chunk size, low faithfulness → tighten grounding prompt, low recall → increase k.

**LangSmith tracing** — every RAG call (retrieval + generation) is traced automatically via LangChain. Token usage, cost, and latency are visible per call in the LangSmith dashboard.

---

## What I Learned

- Evaluation frameworks measure different things — RAGAS is RAG-specific, G-Eval is domain-flexible, DeepEval is general-purpose. Using all three gives a complete picture.
- Score drops are diagnostic, not failures — mixing document types lowered precision from 1.0 to 0.75, which told me exactly what to fix (separate collections, smaller chunks).
- The grounding prompt is the most important single line in a RAG system — "Answer ONLY using the context" is what keeps faithfulness at 1.0.
- G-Eval rubrics are where domain expertise matters — defining what "good" means for your specific use case is a skill, not a configuration option.