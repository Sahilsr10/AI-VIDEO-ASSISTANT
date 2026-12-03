"""Unit tests for Chroma vector store reset, session isolation, and RAG retrieval."""

import tempfile
import unittest

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from core.rag_engine import ask_question, build_rag_chain
from core.vector_store import build_vector_store, delete_collection


class DeterministicFakeEmbeddings(Embeddings):
    """Lightweight deterministic embeddings for offline vector store tests."""

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            float(sum(1 for ch in lowered if ch in "aeiou")),
            float(len(lowered.split())),
            float(lowered.count("alpha")),
            float(lowered.count("beta")),
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class VectorStoreTests(unittest.TestCase):
    def test_rebuild_with_same_collection_name_resets_chunks(self) -> None:
        embeddings = DeterministicFakeEmbeddings()
        transcript_a = ("Alpha project kickoff meeting notes. " * 40).strip()

        with tempfile.TemporaryDirectory() as tmpdir:
            vs1 = build_vector_store(
                transcript_a,
                collection_name="shared_test",
                reset=True,
                embeddings=embeddings,
                persist_directory=tmpdir,
            )
            count_first = vs1._collection.count()
            self.assertGreater(count_first, 1)

            vs2 = build_vector_store(
                transcript_a,
                collection_name="shared_test",
                reset=True,
                embeddings=embeddings,
                persist_directory=tmpdir,
            )
            count_second = vs2._collection.count()
            self.assertEqual(count_first, count_second)

    def test_default_sessions_are_isolated_across_videos(self) -> None:
        embeddings = DeterministicFakeEmbeddings()
        transcript_a = "Alpha rocket launch schedule confirmed for Monday."
        transcript_b = "Beta database migration scheduled for Friday."

        with tempfile.TemporaryDirectory() as tmpdir:
            vs_a = build_vector_store(
                transcript_a,
                embeddings=embeddings,
                persist_directory=tmpdir,
            )
            vs_b = build_vector_store(
                transcript_b,
                embeddings=embeddings,
                persist_directory=tmpdir,
            )

            self.assertNotEqual(vs_a._collection.name, vs_b._collection.name)
            docs_b = vs_b.similarity_search("Alpha rocket", k=4)
            joined = " ".join(doc.page_content for doc in docs_b)
            self.assertIn("Beta database", joined)
            self.assertNotIn("Alpha rocket", joined)

            delete_collection(vs_a._collection.name, persist_directory=tmpdir)
            delete_collection("nonexistent_collection", persist_directory=tmpdir)

    def test_empty_transcript_raises_value_error(self) -> None:
        embeddings = DeterministicFakeEmbeddings()
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                build_vector_store("   ", embeddings=embeddings, persist_directory=tmpdir)

    def test_build_rag_chain_and_ask_question(self) -> None:
        embeddings = DeterministicFakeEmbeddings()
        fake_llm = FakeListChatModel(responses=["Friday is the migration date."])

        with tempfile.TemporaryDirectory() as tmpdir:
            session = build_rag_chain(
                "Beta database migration scheduled for Friday.",
                embeddings=embeddings,
                persist_directory=tmpdir,
                llm=fake_llm,
            )
            answer = ask_question(session, "When is the migration?")
            self.assertEqual(answer, "Friday is the migration date.")


if __name__ == "__main__":
    unittest.main()
