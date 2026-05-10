"""
RAG pipeline — retrieves relevant chunks then generates an answer.

Two steps:
  1. Retriever: similarity search in ChromaDB → top-k chunks
  2. Generator: LLM reads chunks + question → grounded answer
"""
import logging
from langchain_chroma import Chroma

from rag_eval.config import get_settings
from rag_eval.llm.factory import LLMFactory
from rag_eval.llm.base import BaseLLMClient
from rag_eval.models import AskRequest, AskResponse, RetrievedChunk
from rag_eval.rag.ingestion import get_vectorstore

logger = logging.getLogger(__name__)

# System prompt — instructs the LLM to stay grounded in provided context
# This is the single most important thing for faithfulness scores
RAG_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the provided context.

Rules:
1. Answer using ONLY information present in the context below
2. If the answer is not in the context, say "I don't have enough information to answer this."
3. Do not add information from your training data
4. Be concise and direct
5. Quote relevant parts of the context when helpful"""


def _build_user_prompt(question: str, chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(
        f"[Chunk {i+1}]:\n{chunk}" for i, chunk in enumerate(chunks)
    )
    return f"""Context:
{context}

Question: {question}

Answer based only on the context above:"""


def ask(
    request: AskRequest,
    llm: BaseLLMClient | None = None,
    vectorstore: Chroma | None = None,
) -> AskResponse:
    """
    Full RAG pipeline: retrieve relevant chunks, then generate answer.

    Args:
        request:     AskRequest with question + collection + k
        llm:         Optional injected LLM client (for testing)
        vectorstore: Optional injected vector store (for testing)

    Returns:
        AskResponse with answer, retrieved chunks, and token usage
    """
    cfg = get_settings()

    if llm is None:
        llm = LLMFactory.from_config()
    if vectorstore is None:
        vectorstore = get_vectorstore()

    # Step 1: Retrieve top-k most relevant chunks via cosine similarity
    logger.info("Retrieving top-%d chunks for question: %s", request.k, request.question[:60])
    results = vectorstore.similarity_search_with_score(
        query=request.question,
        k=request.k,
    )

    retrieved_chunks = [
        RetrievedChunk(
            content=doc.page_content,
            source=doc.metadata.get("source", ""),
            score=float(score),
        )
        for doc, score in results
    ]

    chunk_texts = [c.content for c in retrieved_chunks]
    logger.info("Retrieved %d chunks", len(chunk_texts))

    # Step 2: Generate answer grounded in retrieved chunks
    response = llm.complete(
        system_prompt=RAG_SYSTEM_PROMPT,
        user_prompt=_build_user_prompt(request.question, chunk_texts),
        temperature=cfg.llm_temperature,
        max_tokens=cfg.llm_max_tokens,
    )

    logger.info(
        "Generated answer (tokens: in=%d out=%d)",
        response.input_tokens,
        response.output_tokens,
    )

    return AskResponse(
        question=request.question,
        answer=response.content,
        retrieved_chunks=retrieved_chunks,
        model=response.model,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
    )