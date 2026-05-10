"""
G-Eval evaluation — LLM-as-judge with custom rubrics.

Unlike RAGAS (which uses fixed metrics), G-Eval lets you define
exactly what "good" means for your specific domain.

We define 3 rubrics:
  1. Groundedness  — is every claim traceable to the context?
  2. Conciseness   — does the answer avoid unnecessary padding?
  3. Completeness  — does the answer cover all parts of the question?
"""
import logging
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from rag_eval.models import EvalSample, GevalScore

logger = logging.getLogger(__name__)


# ── Define rubrics ─────────────────────────────────────────────────────────────
# Each rubric is a GEval metric with a natural language criteria string.
# The LLM judge reads the criteria and scores 0.0 to 1.0.

GROUNDEDNESS_METRIC = GEval(
    name="Groundedness",
    criteria="""
    Evaluate whether every factual claim in the answer is directly
    supported by the provided context. Score based on:
    - 1.0: Every claim is explicitly supported by the context
    - 0.7: Most claims are supported, minor extrapolation
    - 0.4: Some claims lack context support
    - 0.0: Answer contains significant unsupported claims
    """,
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.CONTEXT,
    ],
    threshold=0.7,
)

CONCISENESS_METRIC = GEval(
    name="Conciseness",
    criteria="""
    Evaluate whether the answer is appropriately concise:
    - 1.0: Answers directly without padding or repetition
    - 0.7: Mostly concise with minor verbosity
    - 0.4: Noticeably verbose or repetitive
    - 0.0: Excessively long, padded, or off-topic
    """,
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
    ],
    threshold=0.6,
)

COMPLETENESS_METRIC = GEval(
    name="Completeness",
    criteria="""
    Evaluate whether the answer addresses all parts of the question:
    - 1.0: Fully addresses every aspect of the question
    - 0.7: Addresses main question, misses minor parts
    - 0.4: Partially answers the question
    - 0.0: Does not answer the question
    """,
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    threshold=0.6,
)

ALL_METRICS = [GROUNDEDNESS_METRIC, CONCISENESS_METRIC, COMPLETENESS_METRIC]


def evaluate(samples: list[EvalSample]) -> list[GevalScore]:
    """
    Run G-Eval rubrics on a list of QA samples.
    Averages scores across all samples per metric.

    Returns:
        List of GevalScore — one per rubric
    """
    logger.info("Running G-Eval on %d samples with %d rubrics...", len(samples), len(ALL_METRICS))

    # Accumulate scores per metric across all samples
    scores: dict[str, list[float]] = {m.name: [] for m in ALL_METRICS}
    reasons: dict[str, str] = {}

    for sample in samples:
        test_case = LLMTestCase(
            input=sample.question,
            actual_output=sample.answer,
            expected_output=sample.ground_truth,
            context=sample.contexts,
        )

        for metric in ALL_METRICS:
            try:
                metric.measure(test_case)
                scores[metric.name].append(metric.score)
                reasons[metric.name] = metric.reason or ""
            except Exception as e:
                logger.warning("G-Eval metric %s failed: %s", metric.name, e)
                scores[metric.name].append(0.0)

    # Build result per metric
    results = []
    for metric in ALL_METRICS:
        avg_score = round(sum(scores[metric.name]) / len(scores[metric.name]), 3) if scores[metric.name] else 0.0
        results.append(GevalScore(
            name=metric.name,
            score=avg_score,
            reason=reasons.get(metric.name, ""),
            passed=avg_score >= metric.threshold,
        ))
        logger.info("G-Eval %s: %.2f", metric.name, avg_score)

    return results