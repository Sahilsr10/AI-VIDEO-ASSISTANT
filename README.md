# MeetingMind — AI Video & Meeting Intelligence

**MeetingMind** converts uploaded meeting recordings or YouTube videos into structured executive summaries, grounded action items, key decisions, open questions, and an interactive transcript-grounded RAG chat workspace.

---

## Key Features

- **Flexible Media Ingestion**: Upload audio/video files directly in the Streamlit UI (`.mp4`, `.mp3`, `.wav`, `.m4a`, `.webm`, etc.) or paste a YouTube URL (`yt-dlp` + `FFmpeg` + `pydub`), normalized to 16 kHz mono WAV and split into 5-minute chunks.
- **Dual Whisper Speech-to-Text Backends**:
  - **Groq Whisper API** (`whisper-large-v3-turbo`) for fast, cloud-ready transcription with minimal server footprint.
  - **Local OpenAI Whisper** (optional offline fallback via `requirements-local.txt`) with dynamic `WHISPER_MODEL` selection.
- **Map-Reduce Summarisation & Chunked Insight Extraction**: Handles long transcripts by chunking via `RecursiveCharacterTextSplitter` and running LangChain LCEL map-reduce chains on Groq Llama 3.1 (`llama-3.1-8b-instant`) for:
  - Executive summary & concise title generation
  - Action items (with grounded owner attribution — marked `Unassigned` whenever a speaker is not explicitly named)
  - Key decisions & unresolved open questions
- **Session-Isolated RAG Chat**: Indexes each processed transcript into a dedicated, reset-safe Chroma vector collection using HuggingFace `all-MiniLM-L6-v2` embeddings (`langchain-huggingface`) so prior videos never leak into current Q&A.
- **Safe Rendering & Markdown Export**: Escapes all transcript and LLM output before HTML rendering, renders structured lists cleanly, and exports full meeting notes as `.md`.

---

## Architecture

```text
Video / Audio Upload or YouTube URL
        │
        ▼
utils/audio_processor.py   ──► FFmpeg + pydub (16kHz mono WAV, 5-min chunks, auto-cleanup)
        │
        ▼
core/transcriber.py        ──► Groq Whisper API (default) or Local Whisper
        │
        ├──► core/summarizer.py    ──► LCEL Map-Reduce Summary & Title (Groq Llama 3.1)
        ├──► core/extractor.py     ──► Chunked Action Items / Decisions / Questions
        └──► core/vector_store.py  ──► Isolated Chroma Collection (HuggingFace Embeddings)
                                            │
                                            ▼
                                     core/rag_engine.py  ──► Transcript-grounded Q&A
```

---

## Project Structure

```text
├── app.py                     # Streamlit web interface (MeetingMind)
├── main.py                    # CLI entry point for local files & URLs
├── packages.txt               # System-level FFmpeg dependency for cloud hosts
├── requirements.txt           # Core / Streamlit Cloud Python dependencies
├── requirements-local.txt     # Optional local offline Whisper + PyTorch deps
├── .env.example               # Environment variable template
├── core/
│   ├── config.py              # Dynamic env loading & shared ChatGroq factory
│   ├── transcriber.py         # Groq Whisper API & local Whisper transcription
│   ├── summarizer.py          # Single-pass / map-reduce LCEL summarizer & title gen
│   ├── extractor.py           # Chunked map-reduce extractors (actions/decisions/questions)
│   ├── vector_store.py        # Per-session isolated Chroma vector store
│   └── rag_engine.py          # LCEL RAG Q&A chain
├── utils/
│   ├── audio_processor.py     # yt-dlp, FFmpeg/pydub conversion, chunking & cleanup
│   └── ui_helpers.py          # Safe HTML escaping, markdown list formatting, item counts
└── tests/                     # Unit tests (unittest / pytest compatible)
```

---

## Quick Start

### 1. Prerequisites

- Python **3.10+**
- **FFmpeg** installed on your system:
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`
- A **Groq API key** from [console.groq.com](https://console.groq.com)

### 2. Installation

```bash
git clone https://github.com/Sahilsr10/AI-VIDEO-ASSISTANT.git
cd AI-VIDEO-ASSISTANT

python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
# Optional: for offline local Whisper transcription
# pip install -r requirements-local.txt
```

### 3. Configuration

```bash
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env`:

```env
GROQ_API_KEY=gsk_...
TRANSCRIPTION_BACKEND=groq
GROQ_WHISPER_MODEL=whisper-large-v3-turbo
GROQ_LLM_MODEL=llama-3.1-8b-instant
WHISPER_MODEL=small
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

### 4. Run the Web App

```bash
streamlit run app.py
```

### 5. Run the CLI

```bash
python main.py --source /path/to/meeting.mp4
# or with a YouTube URL:
python main.py --source "https://www.youtube.com/watch?v=..." --backend groq --language english
```

---

## Running Tests

All unit tests use Python's standard `unittest` framework (with fake embeddings and mocked LLM/STT clients so they run offline in seconds):

```bash
python -m unittest discover -s tests -v
```

---

## Design Trade-offs & Notes

- **Speaker Attribution**: Standard Whisper transcription does not perform speaker diarization. To prevent hallucinated ownership, `extract_action_items` explicitly defaults `Owner` to `Unassigned` unless a name or role is stated in the spoken transcript.
- **Session Isolation**: Each run indexes into a fresh Chroma collection (and deletes the previous UI session's collection) so multi-video sessions never mix context or duplicate chunks.
- **Deployment**: `packages.txt` (`ffmpeg`) and lowercase `requirements.txt` are included for Streamlit Community Cloud. Note that `sentence-transformers` pulls PyTorch CPU dependencies; for minimal-memory deployments, use `TRANSCRIPTION_BACKEND=groq` instead of installing local `openai-whisper`.
