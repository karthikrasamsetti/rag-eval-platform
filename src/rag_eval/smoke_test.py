"""
Quick smoke test — ingests Wikipedia RAG article, then asks a question.

Run with:
    uv run python -m rag_eval.smoke_test
"""
from rag_eval.config import get_settings
from rag_eval.models import IngestRequest, AskRequest, DocumentSource
from rag_eval.rag.ingestion import ingest
from rag_eval.rag.pipeline import ask


def main() -> None:
    cfg = get_settings()
    print(f"\nProvider : {cfg.llm_provider}")
    print(f"Model    : {cfg.llm_model}")

    # Step 1: Ingest a Wikipedia article about RAG
    print("\n--- Step 1: Ingesting Wikipedia article ---")
    result = ingest(IngestRequest(
        source_type=DocumentSource.URL,
        content="https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
        metadata={"topic": "RAG", "source_name": "Wikipedia"},
    ))
    print(f"Chunks added: {result.chunks_added}")
    print(f"Collection:   {result.collection}")

    # Step 2: Ask a question
    print("\n--- Step 2: Asking a question ---")
    response = ask(AskRequest(
        question="What is retrieval-augmented generation and why is it useful?"
    ))
    print(f"Question: {response.question}")
    print(f"Answer:   {response.answer}")
    print(f"Chunks retrieved: {len(response.retrieved_chunks)}")
    print(f"Tokens — in: {response.input_tokens}  out: {response.output_tokens}")


if __name__ == "__main__":
    main()