"""Map-reduce transcript summarization and title generation via LangChain LCEL + Groq."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.config import get_groq_llm

_SUMMARY_CHUNK_SIZE = 3500
_SUMMARY_CHUNK_OVERLAP = 200


def split_transcript(
    transcript: str,
    chunk_size: int = _SUMMARY_CHUNK_SIZE,
    chunk_overlap: int = _SUMMARY_CHUNK_OVERLAP,
) -> list[str]:
    """Split a transcript into overlapping text chunks for map-reduce LLM processing."""
    if not transcript or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(transcript.strip())


def summarize(transcript: str, llm=None) -> str:
    """Generate a bulleted executive summary using single-pass or map-reduce LCEL chains."""
    chunks = split_transcript(transcript)
    model = llm or get_groq_llm(temperature=0.3)

    if len(chunks) == 1:
        direct_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert meeting summarizer. Summarize this transcript into "
                    "concise, clear markdown bullet points ('- ...') capturing the main topics, "
                    "context, and outcomes. Only use facts present in the transcript.",
                ),
                ("human", "{text}"),
            ]
        )
        chain = direct_prompt | model | StrOutputParser()
        return chain.invoke({"text": chunks[0]}).strip()

    map_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Summarize this portion of a transcript concisely in bullet points."),
            ("human", "{text}"),
        ]
    )
    map_chain = map_prompt | model | StrOutputParser()
    chunk_summaries = [map_chain.invoke({"text": chunk}).strip() for chunk in chunks]

    reduce_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert meeting summarizer. Combine these partial summaries "
                "into one cohesive, non-redundant executive summary formatted as markdown bullet points ('- ...').",
            ),
            ("human", "{text}"),
        ]
    )
    reduce_chain = reduce_prompt | model | StrOutputParser()
    return reduce_chain.invoke({"text": "\n\n".join(chunk_summaries)}).strip()


def generate_title(transcript: str, llm=None) -> str:
    """Generate a concise professional title (max 8 words) from the transcript."""
    if not transcript or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    model = llm or get_groq_llm(temperature=0.3)
    title_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Based on the transcript, generate a short, descriptive title "
                "(max 8 words). Return only the title text with no quotes or extra commentary.",
            ),
            ("human", "{text}"),
        ]
    )
    chain = title_prompt | model | StrOutputParser()
    return chain.invoke({"text": transcript.strip()[:2500]}).strip().strip('"\'')
