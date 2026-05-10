"""
Ingestion pipeline — loads documents from any source,
splits into chunks, embeds them, and stores in ChromaDB.

Supports:
  PDF  → PyPDFLoader   (financial reports, legal docs)
  URL  → WebBaseLoader (Wikipedia, any webpage)
  TEXT → raw string    (FAQ, product docs, custom content)
"""
import logging
import tempfile
import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_eval.config import get_settings
from rag_eval.models import DocumentSource, IngestRequest, IngestResponse

logger = logging.getLogger(__name__)


def _get_vectorstore(cfg=None) -> Chroma:
    """Return a ChromaDB vector store instance."""
    if cfg is None:
        cfg = get_settings()

    embeddings = OpenAIEmbeddings(
        model=cfg.embedding_model,
        api_key=cfg.openai_api_key,
    )
    return Chroma(
        collection_name=cfg.chroma_collection,
        embedding_function=embeddings,
        persist_directory=cfg.chroma_persist_dir,
    )


def _load_documents(request: IngestRequest) -> list[Document]:
    """
    Load raw documents from the source.
    Returns a list of LangChain Document objects.
    """
    match request.source_type:

        case DocumentSource.PDF:
            # content = file path to a PDF
            loader = PyPDFLoader(request.content)
            docs = loader.load()
            logger.info("Loaded PDF: %s (%d pages)", request.content, len(docs))
            return docs

        case DocumentSource.URL:
            # content = http(s) URL
            loader = WebBaseLoader(web_paths=[request.content])
            docs = loader.load()
            logger.info("Loaded URL: %s (%d docs)", request.content, len(docs))
            return docs

        case DocumentSource.TEXT:
            # content = raw text string
            doc = Document(
                page_content=request.content,
                metadata={"source": "text_input", **request.metadata},
            )
            logger.info("Loaded raw text (%d chars)", len(request.content))
            return [doc]

        case _:
            raise ValueError(f"Unknown source type: {request.source_type}")


def ingest(request: IngestRequest) -> IngestResponse:
    """
    Full ingestion pipeline:
      1. Load documents from source
      2. Split into overlapping chunks
      3. Embed each chunk
      4. Store in ChromaDB

    Returns IngestResponse with chunk count.
    """
    cfg = get_settings()

    # Step 1: Load
    docs = _load_documents(request)

    # Step 2: Split
    # RecursiveCharacterTextSplitter tries to split on paragraphs first,
    # then sentences, then words — preserving semantic coherence
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    logger.info("Split into %d chunks (size=%d overlap=%d)", len(chunks), cfg.chunk_size, cfg.chunk_overlap)

    # Add user metadata to all chunks
    for chunk in chunks:
        chunk.metadata.update(request.metadata)

    # Step 3 + 4: Embed and store
    vectorstore = _get_vectorstore(cfg)
    vectorstore.add_documents(chunks)
    logger.info("Stored %d chunks in ChromaDB collection: %s", len(chunks), cfg.chroma_collection)

    return IngestResponse(
        collection=cfg.chroma_collection,
        chunks_added=len(chunks),
        source_type=request.source_type,
        message=f"Successfully ingested {len(chunks)} chunks from {request.source_type} source.",
    )


def get_vectorstore() -> Chroma:
    """Public accessor for the vector store — used by retriever."""
    return _get_vectorstore()