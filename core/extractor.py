"""Chunk-aware insight extraction (action items, decisions, open questions) via LCEL."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from core.config import get_groq_llm
from core.summarizer import split_transcript

_EXTRACTION_CHUNK_SIZE = 5000
_EXTRACTION_CHUNK_OVERLAP = 250


def _build_chain(system_prompt: str, llm=None):
    """Build a standard system+human -> LLM -> string LCEL chain."""
    model = llm or get_groq_llm(temperature=0.2)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{text}"),
        ]
    )
    return prompt | model | StrOutputParser()


def _extract_with_chunking(
    transcript: str,
    map_prompt: str,
    reduce_prompt: str,
    empty_sentinel: str,
    llm=None,
) -> str:
    """Run extraction on a single chunk or map-reduce across long transcripts."""
    chunks = split_transcript(
        transcript,
        chunk_size=_EXTRACTION_CHUNK_SIZE,
        chunk_overlap=_EXTRACTION_CHUNK_OVERLAP,
    )
    model = llm or get_groq_llm(temperature=0.2)
    map_chain = _build_chain(map_prompt, llm=model)

    if len(chunks) == 1:
        result = map_chain.invoke({"text": chunks[0]}).strip()
        return result or empty_sentinel

    partial_results: list[str] = []
    sentinel_lower = empty_sentinel.lower().rstrip(".")
    for chunk in chunks:
        chunk_out = map_chain.invoke({"text": chunk}).strip()
        if chunk_out and sentinel_lower not in chunk_out.lower():
            partial_results.append(chunk_out)

    if not partial_results:
        return empty_sentinel

    reduce_chain = _build_chain(reduce_prompt, llm=model)
    merged = reduce_chain.invoke({"text": "\n\n".join(partial_results)}).strip()
    return merged or empty_sentinel


def extract_action_items(transcript: str, llm=None) -> str:
    """Extract action items with grounded owner attribution (never guessing speakers)."""
    sentinel = "No action items found."
    map_prompt = (
        "You are an expert meeting analyst. From the transcript excerpt below, "
        "extract only concrete action items explicitly committed to or requested.\n"
        "For each action item include:\n"
        "- Task description\n"
        "- Owner: ONLY name a person or role if explicitly stated in the transcript; "
        "otherwise write 'Unassigned' (never guess or invent names)\n"
        "- Deadline: if mentioned, else 'Not specified'\n\n"
        f"Format as a numbered list ('1. ...'). If none are present, reply with exactly: {sentinel}"
    )
    reduce_prompt = (
        "You are an expert meeting analyst. Merge and deduplicate these partial action item lists "
        "from consecutive segments of the same meeting into a single clean numbered list ('1. ...'). "
        "Preserve 'Unassigned' whenever an owner was not explicitly named. "
        f"If there are no valid action items, reply with exactly: {sentinel}"
    )
    return _extract_with_chunking(transcript, map_prompt, reduce_prompt, sentinel, llm=llm)


def extract_key_decisions(transcript: str, llm=None) -> str:
    """Extract finalized key decisions across the full transcript."""
    sentinel = "No key decisions found."
    map_prompt = (
        "You are an expert meeting analyst. From the transcript excerpt below, "
        "extract all clear decisions or agreements made. "
        f"Format as a numbered list ('1. ...'). If none are present, reply with exactly: {sentinel}"
    )
    reduce_prompt = (
        "You are an expert meeting analyst. Merge and deduplicate these partial decision lists "
        "from consecutive segments of the same meeting into a single clean numbered list ('1. ...'). "
        f"If there are no key decisions, reply with exactly: {sentinel}"
    )
    return _extract_with_chunking(transcript, map_prompt, reduce_prompt, sentinel, llm=llm)


def extract_questions(transcript: str, llm=None) -> str:
    """Extract unresolved questions or open follow-ups across the full transcript."""
    sentinel = "No open questions found."
    map_prompt = (
        "You are an expert meeting analyst. From the transcript excerpt below, "
        "extract all unresolved questions or topics needing follow-up. "
        f"Format as a numbered list ('1. ...'). If none are present, reply with exactly: {sentinel}"
    )
    reduce_prompt = (
        "You are an expert meeting analyst. Merge and deduplicate these partial open question lists "
        "from consecutive segments of the same meeting into a single clean numbered list ('1. ...'). "
        f"If there are no open questions, reply with exactly: {sentinel}"
    )
    return _extract_with_chunking(transcript, map_prompt, reduce_prompt, sentinel, llm=llm)
