"""Speech-to-text transcription using Groq Whisper API or local OpenAI Whisper."""

from typing import Any

from core.config import (
    get_groq_api_key,
    get_groq_whisper_model,
    get_transcription_backend,
    get_whisper_model_name,
)

_loaded_models: dict[str, Any] = {}

_LANGUAGE_CODES = {
    "auto": None,
    "english": "en",
    "en": "en",
    "hindi": "hi",
    "hi": "hi",
    "spanish": "es",
    "es": "es",
    "french": "fr",
    "fr": "fr",
    "german": "de",
    "de": "de",
}


def _normalize_language(language: str | None) -> str | None:
    """Convert human-readable language selection into an ISO-639-1 code or None for auto-detect."""
    if not language:
        return None
    cleaned = language.strip().lower()
    if cleaned in _LANGUAGE_CODES:
        return _LANGUAGE_CODES[cleaned]
    if len(cleaned) == 2 and cleaned.isalpha():
        return cleaned
    return None


def load_local_model(model_name: str | None = None) -> Any:
    """Lazily import and cache a local OpenAI Whisper model by name."""
    target_model = model_name or get_whisper_model_name()
    if target_model not in _loaded_models:
        try:
            import whisper
        except ImportError as exc:
            raise ImportError(
                "Local Whisper backend requires 'openai-whisper' and 'torch'. "
                "Install them with 'pip install -r requirements-local.txt' or use the 'groq' backend."
            ) from exc
        _loaded_models[target_model] = whisper.load_model(target_model)
    return _loaded_models[target_model]


def transcribe_chunk_local(
    chunk_path: str,
    language: str | None = None,
    model_name: str | None = None,
) -> str:
    """Transcribe a single WAV chunk with a local OpenAI Whisper model."""
    model = load_local_model(model_name=model_name)
    lang_code = _normalize_language(language)
    options: dict[str, Any] = {"task": "transcribe"}
    if lang_code:
        options["language"] = lang_code
    result = model.transcribe(chunk_path, **options)
    return str(result.get("text", "")).strip()


def transcribe_chunk_groq(
    chunk_path: str,
    language: str | None = None,
    model_name: str | None = None,
) -> str:
    """Transcribe a single WAV chunk using the Groq Whisper API."""
    from groq import Groq

    client = Groq(api_key=get_groq_api_key())
    target_model = model_name or get_groq_whisper_model()
    lang_code = _normalize_language(language)

    with open(chunk_path, "rb") as audio_file:
        kwargs: dict[str, Any] = {
            "file": audio_file,
            "model": target_model,
            "response_format": "text",
            "temperature": 0.0,
        }
        if lang_code:
            kwargs["language"] = lang_code
        transcription = client.audio.transcriptions.create(**kwargs)

    if isinstance(transcription, str):
        return transcription.strip()
    return str(getattr(transcription, "text", transcription)).strip()


def transcribe_all(
    chunks: list[str],
    language: str | None = "english",
    backend: str | None = None,
) -> str:
    """Transcribe an ordered list of audio chunk paths and return the combined transcript."""
    if not chunks:
        raise ValueError("No audio chunks provided for transcription.")

    selected_backend = (backend or get_transcription_backend()).strip().lower()
    if selected_backend not in {"groq", "local"}:
        raise ValueError(f"Unsupported transcription backend: '{selected_backend}'. Use 'groq' or 'local'.")

    parts: list[str] = []
    for chunk_path in chunks:
        if selected_backend == "local":
            text = transcribe_chunk_local(chunk_path, language=language)
        else:
            text = transcribe_chunk_groq(chunk_path, language=language)
        if text:
            parts.append(text)

    transcript = " ".join(parts).strip()
    if not transcript:
        raise ValueError("Transcription produced no speech text from the provided audio.")
    return transcript
