"""
RAGAS evaluation — measures RAG pipeline quality across 4 dimensions.

faithfulness:      Is the answer supported by the retrieved context?
answer_relevancy:  Does the answer address the question?
context_precision: Were the retrieved chunks actually relevant?
context_recall:    Did we retrieve all chunks needed for a complete answer?
"""
import logging
from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate as ragas_evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from rag_eval.config import get_settings
from rag_eval.models import EvalSample, RagasScores

logger = logging.getLogger(__name__)


def evaluate(samples: list[EvalSample]) -> RagasScores:
    """
    Run RAGAS evaluation on a list of QA samples.

    Explicitly passes LLM + embeddings to RAGAS so it uses our
    configured model instead of trying to create its own client.
    """
    cfg = get_settings()
    logger.info("Running RAGAS evaluation on %d samples...", len(samples))

    # Wrap LangChain clients for RAGAS
    # RAGAS needs these explicitly — otherwise it fails with embed_query errors
    ragas_llm = LangchainLLMWrapper(ChatOpenAI(
        model=cfg.llm_model,
        api_key=cfg.openai_api_key,
    ))
    ragas_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(
        model=cfg.embedding_model,
        api_key=cfg.openai_api_key,
    ))

    # Build HuggingFace Dataset — RAGAS expected format
    data = {
        "question":     [s.question     for s in samples],
        "answer":       [s.answer       for s in samples],
        "contexts":     [s.contexts     for s in samples],
        "ground_truth": [s.ground_truth for s in samples],
    }
    dataset = Dataset.from_dict(data)

    result = ragas_evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
    )

    scores = result.to_pandas()

    def avg(col: str) -> float:
        if col not in scores.columns:
            return 0.0
        val = scores[col].mean()
        return round(float(val), 3) if not __import__("math").isnan(val) else 0.0

    ragas_scores = RagasScores(
        faithfulness=avg("faithfulness"),
        answer_relevancy=avg("answer_relevancy"),
        context_precision=avg("context_precision"),
        context_recall=avg("context_recall"),
    )

    logger.info(
        "RAGAS — faithfulness=%.2f relevancy=%.2f precision=%.2f recall=%.2f",
        ragas_scores.faithfulness,
        ragas_scores.answer_relevancy,
        ragas_scores.context_precision,
        ragas_scores.context_recall,
    )
    return ragas_scores