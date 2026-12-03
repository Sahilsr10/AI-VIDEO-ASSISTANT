"""Unit tests for chunked extraction, owner grounding, and summarization chains."""

import unittest

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from core.summarizer import generate_title, summarize


class ExtractorAndSummarizerTests(unittest.TestCase):
    def test_summarize_single_chunk_runs_single_call(self) -> None:
        fake_llm = FakeListChatModel(responses=["- Covered sprint goals"])
        result = summarize("Short meeting transcript about sprint goals.", llm=fake_llm)
        self.assertEqual(result, "- Covered sprint goals")

    def test_summarize_long_transcript_runs_map_reduce(self) -> None:
        long_text = ("We discussed backend latency and caching strategy. " * 150).strip()
        # 2+ chunks -> map calls + 1 reduce call
        fake_llm = FakeListChatModel(
            responses=[
                "- Part 1 summary",
                "- Part 2 summary",
                "- Part 3 summary",
                "- Final combined summary",
            ]
        )
        result = summarize(long_text, llm=fake_llm)
        self.assertIn("summary", result.lower())

    def test_generate_title_strips_quotes(self) -> None:
        fake_llm = FakeListChatModel(responses=['"Q3 Backend Architecture Review"'])
        self.assertEqual(
            generate_title("Let's review the Q3 backend architecture.", llm=fake_llm),
            "Q3 Backend Architecture Review",
        )

    def test_extractors_chunk_long_transcripts_and_consolidate(self) -> None:
        long_text = ("Action item discussion about deployment pipeline. " * 200).strip()
        fake_llm = FakeListChatModel(
            responses=[
                "1. Deploy staging build — Owner: Unassigned — Deadline: Friday",
                "No action items found.",
                "1. Deploy staging build — Owner: Unassigned — Deadline: Friday",
            ]
        )
        result = extract_action_items(long_text, llm=fake_llm)
        self.assertIn("Unassigned", result)

    def test_extractors_return_sentinel_when_all_chunks_empty(self) -> None:
        long_text = ("General casual conversation without decisions. " * 200).strip()
        fake_llm = FakeListChatModel(
            responses=[
                "No key decisions found.",
                "No key decisions found.",
                "No key decisions found.",
            ]
        )
        result = extract_key_decisions(long_text, llm=fake_llm)
        self.assertEqual(result, "No key decisions found.")

    def test_extract_questions_single_chunk(self) -> None:
        fake_llm = FakeListChatModel(responses=["1. Should we migrate to Postgres 16?"])
        result = extract_questions("Should we migrate to Postgres 16?", llm=fake_llm)
        self.assertEqual(result, "1. Should we migrate to Postgres 16?")


if __name__ == "__main__":
    unittest.main()
