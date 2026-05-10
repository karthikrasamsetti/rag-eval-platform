import logging
from fastapi import FastAPI, HTTPException
from rag_eval.config import get_settings
from rag_eval.evaluation.engine import run_evaluation
from rag_eval.models import (
    AskRequest, AskResponse,
    EvalReport, EvaluateRequest,
    IngestRequest, IngestResponse,
)
from rag_eval.rag.ingestion import ingest
from rag_eval.rag.pipeline import ask

cfg = get_settings()
logging.basicConfig(level=cfg.log_level, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Eval Platform",
    description="Ingest documents, ask questions, and evaluate RAG quality with RAGAS + G-Eval + DeepEval",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": cfg.llm_model, "provider": cfg.llm_provider}


@app.post("/ingest", response_model=IngestResponse)
def ingest_document(request: IngestRequest) -> IngestResponse:
    """Ingest a PDF, URL, or text document into ChromaDB."""
    try:
        return ingest(request)
    except Exception as e:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest) -> AskResponse:
    """Ask a question — retrieves context from ChromaDB and generates a grounded answer."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    try:
        return ask(request)
    except Exception as e:
        logger.exception("RAG pipeline failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/evaluate", response_model=EvalReport)
def evaluate(request: EvaluateRequest) -> EvalReport:
    """
    Run full evaluation — RAGAS + G-Eval + DeepEval — on a set of QA pairs.
    Provide questions + ground_truth answers; the platform runs the RAG
    pipeline internally and scores the outputs.
    """
    if not request.samples:
        raise HTTPException(status_code=400, detail="No samples provided")
    try:
        return run_evaluation(
            qa_pairs=request.samples,
            collection=request.collection,
            run_label=request.run_label,
        )
    except Exception as e:
        logger.exception("Evaluation failed")
        raise HTTPException(status_code=500, detail=str(e)) from e