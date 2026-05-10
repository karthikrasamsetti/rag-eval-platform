"""
Evaluation engine — orchestrates RAGAS + G-Eval + DeepEval.

Usage:
    from rag_eval.evaluation.engine import run_evaluation
    report = run_evaluation(samples, collection="my_docs")
"""
import logging
import uuid
from datetime import datetime, timezone

from rag_eval.config import get_settings
from rag_eval.evaluation import ragas_evaluator, geval_evaluator, deepeval_evaluator
from rag_eval.models import EvalSample, EvalReport
from rag_eval.rag.pipeline import ask
from rag_eval.models import AskRequest

logger = logging.getLogger(__name__)


def _build_samples(
    qa_pairs: list[dict[str, str]],
    collection: str,
) -> list[EvalSample]:
    """
    Run the RAG pipeline on each QA pair to get answers + contexts.
    This is what makes the eval platform useful — you provide questions
    and ground truth, the platform retrieves and generates, then evaluates.
    """
    samples = []
    for i, pair in enumerate(qa_pairs):
        question     = pair["question"]
        ground_truth = pair.get("ground_truth", "")

        logger.info("RAG pipeline for sample %d/%d: %s", i + 1, len(qa_pairs), question[:60])

        try:
            response = ask(AskRequest(question=question, collection=collection))
            samples.append(EvalSample(
                question=question,
                answer=response.answer,
                contexts=[c.content for c in response.retrieved_chunks],
                ground_truth=ground_truth,
            ))
        except Exception as e:
            logger.error("RAG pipeline failed for question '%s': %s", question[:40], e)
            # Add a failed sample so eval still runs on remaining
            samples.append(EvalSample(
                question=question,
                answer="[Pipeline error]",
                contexts=[""],
                ground_truth=ground_truth,
            ))

    return samples


def _compute_overall_score(report_data: dict) -> float:
    import math
    """
    Weighted average across all frameworks:
      RAGAS avg (40%) + G-Eval avg (30%) + DeepEval avg (30%)
    """
    ragas   = report_data["ragas"]
    geval   = report_data["geval"]
    deepev  = report_data["deepeval"]

    vals = [ragas.faithfulness, ragas.answer_relevancy, ragas.context_precision, ragas.context_recall]
    ragas_avg  = sum(v for v in vals if not math.isnan(v)) / max(len([v for v in vals if not math.isnan(v)]), 1)
    geval_avg  = sum(g.score for g in geval) / len(geval) if geval else 0.0
    deep_avg   = (deepev.hallucination + deepev.answer_relevancy) / 2

    return round(ragas_avg * 0.4 + geval_avg * 0.3 + deep_avg * 0.3, 3)


def run_evaluation(
    qa_pairs: list[dict[str, str]],
    collection: str = "rag_eval_docs",
    run_label: str = "",
) -> EvalReport:
    """
    Full evaluation pipeline:
      1. Run RAG on each QA pair → get answers + contexts
      2. Score with RAGAS
      3. Score with G-Eval
      4. Score with DeepEval
      5. Combine into unified EvalReport

    Args:
        qa_pairs:   List of {question, ground_truth} dicts
        collection: ChromaDB collection to query
        run_label:  Optional label for this run (e.g. "prompt-v2")

    Returns:
        EvalReport with all scores + overall weighted average
    """
    cfg = get_settings()
    run_id = str(uuid.uuid4())[:8]

    logger.info(
        "Starting evaluation run %s — %d samples, collection=%s",
        run_id, len(qa_pairs), collection,
    )

    # Step 1: Build samples by running RAG pipeline
    samples = _build_samples(qa_pairs, collection)

    # Steps 2-4: Run all evaluators
    logger.info("Running RAGAS...")
    ragas_scores = ragas_evaluator.evaluate(samples)

    logger.info("Running G-Eval...")
    geval_scores = geval_evaluator.evaluate(samples)

    logger.info("Running DeepEval...")
    deep_scores = deepeval_evaluator.evaluate(samples)

    # Step 5: Combine
    report_data = {
        "ragas":   ragas_scores,
        "geval":   geval_scores,
        "deepeval": deep_scores,
    }
    overall = _compute_overall_score(report_data)

    passed_all = (
        ragas_scores.faithfulness >= 0.7
        and ragas_scores.answer_relevancy >= 0.7
        and deep_scores.passed
        and all(g.passed for g in geval_scores)
    )

    label = f" ({run_label})" if run_label else ""
    summary = (
        f"Run {run_id}{label}: overall={overall:.2f} — "
        f"{'All metrics passed ✅' if passed_all else 'Some metrics need improvement ⚠️'}"
    )

    report = EvalReport(
        run_id=run_id,
        timestamp=datetime.now(timezone.utc),
        collection=collection,
        model=cfg.llm_model,
        n_samples=len(samples),
        ragas=ragas_scores,
        geval=geval_scores,
        deepeval=deep_scores,
        overall_score=overall,
        summary=summary,
    )

    logger.info(summary)
    return report