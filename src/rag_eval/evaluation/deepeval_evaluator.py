"""
DeepEval evaluation — hallucination and answer relevancy checks.
Reuses what you already know from scam-analyzer.
"""
import asyncio
import logging
from deepeval.metrics import HallucinationMetric, AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

from rag_eval.models import EvalSample, DeepEvalScores
import nest_asyncio

logger = logging.getLogger(__name__)


def evaluate(samples: list[EvalSample]) -> DeepEvalScores:
    """
    Run DeepEval hallucination + answer relevancy metrics.
    Averages scores across all samples.
    """
    logger.info("Running DeepEval on %d samples...", len(samples))

    hallucination_scores: list[float] = []
    relevancy_scores: list[float]     = []

    hallucination_metric = HallucinationMetric(threshold=0.7)
    relevancy_metric     = AnswerRelevancyMetric(threshold=0.7)

    async def _score_sample(sample: EvalSample) -> tuple[float, float]:
        test_case = LLMTestCase(
            input=sample.question,
            actual_output=sample.answer,
            context=sample.contexts,
            retrieval_context=sample.contexts,
        )
        h = await hallucination_metric.a_measure(test_case)
        r = await relevancy_metric.a_measure(test_case)
        return h, r

    for sample in samples:
        try:         
            nest_asyncio.apply()
            h, r = asyncio.get_event_loop().run_until_complete(_score_sample(sample))
            hallucination_scores.append(h)
            relevancy_scores.append(r)
        except Exception as e:
            logger.warning("DeepEval scoring failed for sample: %s", e)
            hallucination_scores.append(0.0)
            relevancy_scores.append(0.0)

    avg_h = round(sum(hallucination_scores) / len(hallucination_scores), 3)
    avg_r = round(sum(relevancy_scores)     / len(relevancy_scores),     3)

    passed = (avg_h <= 0.3) and (avg_r >= 0.7)

    logger.info("DeepEval — hallucination=%.2f relevancy=%.2f passed=%s", avg_h, avg_r, passed)

    return DeepEvalScores(
        hallucination=avg_h,
        answer_relevancy=avg_r,
        passed=passed,
    )