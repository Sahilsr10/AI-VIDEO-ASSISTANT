"""Command-line entry point for MeetingMind."""

from dotenv import load_dotenv

load_dotenv(override=False)

import argparse

from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from core.rag_engine import ask_question, build_rag_chain
from core.summarizer import generate_title, summarize
from core.transcriber import transcribe_all
from utils.audio_processor import cleanup_audio_artifacts, process_input


def run_pipeline(
    source: str,
    language: str | None = "english",
    backend: str | None = None,
) -> dict:
    """Run the full MeetingMind analysis pipeline on a URL or local media file."""
    print("Starting MeetingMind pipeline...")
    chunks: list[str] = []
    try:
        chunks = process_input(source=source)
        transcript = transcribe_all(chunks, language=language, backend=backend)
    finally:
        if chunks:
            cleanup_audio_artifacts(chunks)

    print(f"Transcription complete ({len(transcript.split())} words).")

    title = generate_title(transcript)
    summary = summarize(transcript)
    action_items = extract_action_items(transcript)
    decisions = extract_key_decisions(transcript)
    questions = extract_questions(transcript)
    rag_session = build_rag_chain(transcript)

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_session": rag_session,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MeetingMind CLI — AI Video & Meeting Intelligence")
    parser.add_argument("--source", help="YouTube URL or local audio/video file path")
    parser.add_argument("--language", default="english", help="Spoken language or 'auto'")
    parser.add_argument(
        "--backend",
        choices=["groq", "local"],
        default=None,
        help="Transcription backend ('groq' API or 'local' Whisper)",
    )
    args = parser.parse_args()

    source = args.source or input("Enter YouTube URL or local file path: ").strip()
    language = None if args.language == "auto" else args.language

    result = run_pipeline(source=source, language=language, backend=args.backend)

    print("\n" + "=" * 60)
    print(f"Title: {result['title']}")
    print(f"\nSummary:\n{result['summary']}")
    print(f"\nAction Items:\n{result['action_items']}")
    print(f"\nKey Decisions:\n{result['key_decisions']}")
    print(f"\nOpen Questions:\n{result['open_questions']}")
    print("=" * 60)

    print("\nChat with your meeting (type 'exit' to quit)\n")
    rag_session = result["rag_session"]
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(rag_session, question)
        print(f"\nMeetingMind: {answer}\n")


if __name__ == "__main__":
    main()
