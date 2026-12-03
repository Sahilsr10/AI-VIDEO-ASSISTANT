"""Chroma vector store management with per-session isolation and clean collection resets."""

import uuid
from functools import lru_cache

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.config import DEFAULT_CHROMA_DIR, get_embedding_model_name

CHROMA_DIR = DEFAULT_CHROMA_DIR
DEFAULT_COLLECTION_NAME = "meeting_transcript"


@lru_cache(maxsize=2)
def _cached_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    """Cache HuggingFaceEmbeddings instances by model name to avoid reloading weights."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
    )


def get_embeddings(model_name: str | None = None) -> HuggingFaceEmbeddings:
    """Return a cached HuggingFaceEmbeddings instance."""
    return _cached_embeddings(model_name or get_embedding_model_name())


def delete_collection(collection_name: str, persist_directory: str = CHROMA_DIR) -> None:
    """Delete an existing Chroma collection if present; ignore if it does not exist."""
    if not collection_name:
        return
    client = chromadb.PersistentClient(path=persist_directory)
    existing = {c.name for c in client.list_collections()}
    if collection_name in existing:
        client.delete_collection(name=collection_name)


def build_vector_store(
    transcript: str,
    collection_name: str | None = None,
    reset: bool = True,
    embeddings=None,
    persist_directory: str = CHROMA_DIR,
) -> Chroma:
    """Split a transcript into chunks and index them into an isolated Chroma collection.

    When collection_name is omitted, a unique session collection name is generated.
    When collection_name is supplied with reset=True, any prior collection with that
    name is deleted first so previous videos never leak into retrieval.
    """
    if not transcript or not transcript.strip():
        raise ValueError("Cannot build vector store from an empty transcript.")

    target_collection = collection_name or f"meeting_{uuid.uuid4().hex[:12]}"
    if reset:
        delete_collection(target_collection, persist_directory=persist_directory)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_text(transcript.strip())
    docs = [
        Document(page_content=chunk, metadata={"chunk_index": i, "collection": target_collection})
        for i, chunk in enumerate(chunks)
    ]

    embedding_fn = embeddings or get_embeddings()
    return Chroma.from_documents(
        documents=docs,
        embedding=embedding_fn,
        collection_name=target_collection,
        persist_directory=persist_directory,
    )


def load_vector_store(
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embeddings=None,
    persist_directory: str = CHROMA_DIR,
) -> Chroma:
    """Load an existing Chroma collection by name."""
    embedding_fn = embeddings or get_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding_fn,
        persist_directory=persist_directory,
    )


def get_retriever(vector_store: Chroma, k: int = 4):
    """Create a similarity retriever over the given Chroma vector store."""
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
