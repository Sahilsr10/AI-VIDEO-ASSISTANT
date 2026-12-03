"""Transcript-grounded RAG Q&A chain powered by LangChain LCEL, Chroma, and Groq."""

from dataclasses import dataclass
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from core.config import get_groq_llm
from core.vector_store import (
    CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
    build_vector_store,
    get_retriever,
    load_vector_store,
)

_RAG_SYSTEM_PROMPT = """You are MeetingMind, an expert meeting assistant. Answer the user's question \
based ONLY on the transcript context provided below.

If the answer is not found in the context, reply:
"I could not find this information in the meeting transcript."

Be concise and accurate. Only attribute statements to a speaker if explicitly named in the text.

Context from transcript:
{context}"""


@dataclass
class RAGSession:
    """Holds an active LCEL RAG chain and its isolated Chroma collection name."""

    chain: Any
    collection_name: str


def format_docs(docs) -> str:
    """Join retrieved Document chunks into a context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def _create_rag_chain(vector_store, k: int = 4, llm=None):
    """Wire retriever -> context formatting -> prompt -> Groq LLM -> string parser."""
    retriever = get_retriever(vector_store, k=k)
    model = llm or get_groq_llm(temperature=0.3)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _RAG_SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )
    return (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | model
        | StrOutputParser()
    )


def build_rag_chain(
    transcript: str,
    collection_name: str | None = None,
    embeddings=None,
    persist_directory: str = CHROMA_DIR,
    k: int = 4,
    llm=None,
) -> RAGSession:
    """Index transcript into a fresh Chroma collection and return a RAGSession."""
    vector_store = build_vector_store(
        transcript=transcript,
        collection_name=collection_name,
        reset=True,
        embeddings=embeddings,
        persist_directory=persist_directory,
    )
    active_collection = vector_store._collection.name
    chain = _create_rag_chain(vector_store, k=k, llm=llm)
    return RAGSession(chain=chain, collection_name=active_collection)


def load_rag_chain(
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embeddings=None,
    persist_directory: str = CHROMA_DIR,
    k: int = 4,
    llm=None,
) -> RAGSession:
    """Load an existing Chroma collection into a RAGSession."""
    vector_store = load_vector_store(
        collection_name=collection_name,
        embeddings=embeddings,
        persist_directory=persist_directory,
    )
    chain = _create_rag_chain(vector_store, k=k, llm=llm)
    return RAGSession(chain=chain, collection_name=collection_name)


def ask_question(rag_session: RAGSession | Any, question: str) -> str:
    """Query a RAGSession or Runnable chain and return the assistant's answer."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    chain = rag_session.chain if isinstance(rag_session, RAGSession) else rag_session
    return str(chain.invoke(question.strip())).strip()
