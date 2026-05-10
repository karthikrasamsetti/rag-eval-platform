from enum import Enum
from pydantic import BaseModel, Field
from datetime import datetime


# ── Document ingestion ────────────────────────────────────────────────────────

class DocumentSource(str, Enum):
    PDF  = "pdf"
    URL  = "url"
    TEXT = "text"


class IngestRequest(BaseModel):
    source_type: DocumentSource
    # For PDF: local file path | For URL: http(s) URL | For TEXT: raw string
    content: str
    metadata: dict[str, str] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    collection: str
    chunks_added: int
    source_type: DocumentSource
    message: str


# ── RAG pipeline ──────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str
    collection: str = "rag_eval_docs"
    k: int = 4        # number of chunks to retrieve

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "question": "What is the refund policy?",
                "collection": "rag_eval_docs",
            }]
        }
    }


class RetrievedChunk(BaseModel):
    content: str
    source: str = ""
    score: float = 0.0


class AskResponse(BaseModel):
    question:        str
    answer:          str
    retrieved_chunks: list[RetrievedChunk]
    model:           str
    input_tokens:    int
    output_tokens:   int


# ── Evaluation ────────────────────────────────────────────────────────────────

class EvalSample(BaseModel):
    """One QA pair for evaluation."""
    question:     str
    answer:       str                     # model's answer
    contexts:     list[str]               # retrieved chunks used
    ground_truth: str = ""                # expected answer (for recall)


class RagasScores(BaseModel):
    faithfulness:      float    # is answer supported by context?
    answer_relevancy:  float    # does answer address the question?
    context_precision: float    # were retrieved chunks relevant?
    context_recall:    float    # did we retrieve all needed chunks?


class GevalScore(BaseModel):
    name:   str
    score:  float
    reason: str
    passed: bool


class DeepEvalScores(BaseModel):
    hallucination:    float
    answer_relevancy: float
    passed:           bool


class EvalReport(BaseModel):
    """Unified report combining all evaluation frameworks."""
    run_id:     str
    timestamp:  datetime
    collection: str
    model:      str
    n_samples:  int

    ragas:    RagasScores
    geval:    list[GevalScore]
    deepeval: DeepEvalScores

    overall_score: float    # weighted average across all frameworks
    summary: str            # one-line verdict


# ── Evaluation request ────────────────────────────────────────────────────────

class EvaluateRequest(BaseModel):
    """
    Evaluate a RAG system against a set of QA pairs.
    Each sample needs: question + ground_truth.
    The platform runs the RAG pipeline to get answer + contexts,
    then scores them across RAGAS, G-Eval, and DeepEval.
    """
    samples:    list[dict[str, str]]   # [{question, ground_truth}, ...]
    collection: str = "rag_eval_docs"
    run_label:  str = ""               # optional label (e.g. "prompt-v2")