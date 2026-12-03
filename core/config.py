"""Runtime configuration and shared LLM factory for MeetingMind."""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

DEFAULT_GROQ_LLM_MODEL = "llama-3.1-8b-instant"
DEFAULT_GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"
DEFAULT_WHISPER_MODEL = "small"
DEFAULT_TRANSCRIPTION_BACKEND = "groq"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CHROMA_DIR = "vector_db"


def load_environment() -> None:
    """Load environment variables from .env without overriding already-set values."""
    load_dotenv(override=False)


def get_groq_api_key() -> str:
    """Return the configured Groq API key or raise a clear configuration error."""
    load_environment()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to your .env file or Streamlit secrets."
        )
    return api_key


def get_groq_llm_model() -> str:
    """Return the configured Groq LLM model name."""
    load_environment()
    return os.getenv("GROQ_LLM_MODEL", DEFAULT_GROQ_LLM_MODEL).strip() or DEFAULT_GROQ_LLM_MODEL


def get_whisper_model_name() -> str:
    """Return the local Whisper model size read dynamically from environment."""
    load_environment()
    return os.getenv("WHISPER_MODEL", DEFAULT_WHISPER_MODEL).strip() or DEFAULT_WHISPER_MODEL


def get_groq_whisper_model() -> str:
    """Return the Groq Whisper API model name."""
    load_environment()
    return (
        os.getenv("GROQ_WHISPER_MODEL", DEFAULT_GROQ_WHISPER_MODEL).strip()
        or DEFAULT_GROQ_WHISPER_MODEL
    )


def get_transcription_backend() -> str:
    """Return the configured transcription backend ('groq' or 'local')."""
    load_environment()
    backend = os.getenv("TRANSCRIPTION_BACKEND", DEFAULT_TRANSCRIPTION_BACKEND).strip().lower()
    if backend not in {"groq", "local"}:
        return DEFAULT_TRANSCRIPTION_BACKEND
    return backend


def get_embedding_model_name() -> str:
    """Return the HuggingFace embedding model name."""
    load_environment()
    return os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip() or DEFAULT_EMBEDDING_MODEL


def get_groq_llm(temperature: float = 0.3, model: str | None = None) -> ChatGroq:
    """Build a ChatGroq client using current environment configuration."""
    return ChatGroq(
        model=model or get_groq_llm_model(),
        api_key=get_groq_api_key(),
        temperature=temperature,
    )
