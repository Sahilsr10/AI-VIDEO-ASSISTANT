"""MeetingMind — Streamlit web application for video & meeting intelligence."""

from dotenv import load_dotenv

load_dotenv(override=False)

import importlib.util
import time

import streamlit as st

from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from core.rag_engine import ask_question, build_rag_chain
from core.summarizer import generate_title, summarize
from core.transcriber import transcribe_all
from core.vector_store import delete_collection
from utils.audio_processor import (
    SUPPORTED_UPLOAD_EXTENSIONS,
    cleanup_audio_artifacts,
    process_input,
)
from utils.ui_helpers import (
    build_markdown_report,
    count_items,
    escape_text,
    render_safe_markdown_html,
)

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MeetingMind — AI Video Intelligence",
    page_icon="◎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Design System CSS ──────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');
:root {
    --bg-primary:    #09090b;
    --bg-secondary:  #0f0f13;
    --bg-tertiary:   #18181b;
    --bg-elevated:   #1c1c22;
    --bg-hover:      #232329;
    --border-subtle: rgba(255,255,255,0.06);
    --border-default:rgba(255,255,255,0.08);
    --border-strong: rgba(255,255,255,0.12);
    --accent-primary:   #6d5cff;
    --accent-hover:     #7e70ff;
    --accent-muted:     rgba(109,92,255,0.12);
    --accent-glow:      rgba(109,92,255,0.25);
    --cyan:        #22d3ee;
    --cyan-muted:  rgba(34,211,238,0.10);
    --green:       #34d399;
    --green-muted: rgba(52,211,153,0.10);
    --amber:       #fbbf24;
    --amber-muted: rgba(251,191,36,0.10);
    --text-primary:    #fafafa;
    --text-secondary:  #a1a1aa;
    --text-tertiary:   #71717a;
    --radius-sm: 6px;
    --radius-md: 10px;
    --radius-lg: 14px;
    --radius-xl: 20px;
    --shadow-sm: 0 1px 2px rgba(0,0,0,0.3);
    --shadow-md: 0 4px 12px rgba(0,0,0,0.4);
    --shadow-glow: 0 0 40px rgba(109,92,255,0.15);
    --transition-fast: 150ms cubic-bezier(0.4,0,0.2,1);
    --transition-base: 250ms cubic-bezier(0.4,0,0.2,1);
}
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    -webkit-font-smoothing: antialiased;
}
.stApp {
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}
.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image: radial-gradient(rgba(255,255,255,0.03) 1px, transparent 1px);
    background-size: 24px 24px;
    pointer-events: none;
    z-index: 0;
}
h1 { font-weight: 800 !important; letter-spacing: -0.03em !important; color: var(--text-primary) !important; }
h2 { font-weight: 700 !important; letter-spacing: -0.02em !important; color: var(--text-primary) !important; }
h3 { font-weight: 600 !important; letter-spacing: -0.01em !important; color: var(--text-primary) !important; }
p, li, span { color: var(--text-secondary) !important; }
section[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border-subtle) !important;
}
.logo-block {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.25rem 0 1rem 0;
}
.logo-icon {
    width: 36px; height: 36px;
    border-radius: var(--radius-md);
    background: linear-gradient(135deg, var(--accent-primary), #8b5cf6);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1rem;
    color: #fff;
    flex-shrink: 0;
    box-shadow: var(--shadow-md), var(--shadow-glow);
}
.logo-text {
    font-size: 1.1rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary) !important;
    line-height: 1.2;
}
.logo-tag {
    font-size: 0.65rem;
    color: var(--text-tertiary) !important;
    font-weight: 400;
    letter-spacing: 0.04em;
}
.section-label {
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-tertiary);
    margin: 1rem 0 0.4rem 0;
}
hr {
    border: none !important;
    border-top: 1px solid var(--border-subtle) !important;
    margin: 1.25rem 0 !important;
}
.stTextInput > div > div > input,
.stSelectbox > div > div,
.stTextArea textarea {
    background: var(--bg-tertiary) !important;
    border: 1px solid var(--border-default) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
    font-size: 0.85rem !important;
}
.stButton > button {
    background: var(--accent-primary) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: var(--radius-md) !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
    padding: 0.55rem 1.25rem !important;
    transition: all var(--transition-fast) !important;
}
.stButton > button:hover {
    background: var(--accent-hover) !important;
    box-shadow: var(--shadow-md), 0 0 20px var(--accent-glow) !important;
    transform: translateY(-1px) !important;
}
.stButton > button[kind="secondary"] {
    background: var(--bg-tertiary) !important;
    border: 1px solid var(--border-default) !important;
    color: var(--text-secondary) !important;
}
.metric-card {
    background: var(--bg-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-lg);
    padding: 1.25rem 1.5rem;
    transition: border-color var(--transition-base), box-shadow var(--transition-base);
}
.metric-card:hover {
    border-color: var(--border-strong);
    box-shadow: var(--shadow-md);
}
.metric-icon {
    width: 32px; height: 32px;
    border-radius: var(--radius-sm);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.95rem;
    margin-bottom: 0.75rem;
}
.metric-icon-purple { background: var(--accent-muted); }
.metric-icon-cyan   { background: var(--cyan-muted);   }
.metric-icon-green  { background: var(--green-muted);  }
.metric-icon-amber  { background: var(--amber-muted);  }
.metric-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-tertiary);
    margin-bottom: 0.25rem;
}
.metric-value {
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary) !important;
}
.content-card {
    background: var(--bg-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    height: 100%;
}
.content-card-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 1rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--border-subtle);
}
.content-card-icon {
    width: 28px; height: 28px;
    border-radius: var(--radius-sm);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.85rem;
    flex-shrink: 0;
}
.content-card-title {
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--text-primary) !important;
}
.content-card-body {
    font-size: 0.85rem;
    line-height: 1.7;
    color: var(--text-secondary);
    white-space: normal;
}
.content-card-body p {
    margin: 0 0 0.6rem 0;
    color: var(--text-secondary);
}
.content-card-body ul,
.content-card-body ol {
    padding-left: 1.25rem;
    margin: 0 0 0.6rem 0;
}
.content-card-body li {
    margin-bottom: 0.45rem;
    color: var(--text-secondary);
}
.content-card-body strong {
    color: var(--text-primary) !important;
}
.title-banner {
    background: linear-gradient(135deg, var(--bg-secondary) 0%, var(--bg-tertiary) 100%);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-xl);
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.title-banner::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent-primary), var(--cyan), var(--green));
}
.title-banner-label {
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent-primary);
    margin-bottom: 0.5rem;
}
.title-banner-text {
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    letter-spacing: -0.02em;
    line-height: 1.3;
}
.transcript-box {
    background: var(--bg-tertiary);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 1.25rem;
    font-size: 0.82rem;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.85;
    max-height: 380px;
    overflow-y: auto;
    color: var(--text-secondary);
    white-space: pre-wrap;
    word-break: break-word;
}
.step-item {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.55rem 0.75rem;
    border-radius: var(--radius-sm);
    margin-bottom: 2px;
    font-size: 0.78rem;
    color: var(--text-secondary);
}
.step-indicator {
    width: 7px; height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
}
.step-done    { background: var(--green); }
.step-active  { background: var(--accent-primary); }
.step-pending { background: var(--bg-hover); border: 1px solid var(--border-default); }
.empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 5.5rem 2rem;
    text-align: center;
}
.empty-icon {
    width: 72px; height: 72px;
    border-radius: var(--radius-xl);
    background: linear-gradient(135deg, var(--accent-muted), var(--cyan-muted));
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.8rem;
    margin-bottom: 1.5rem;
    border: 1px solid var(--border-subtle);
}
.empty-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    margin-bottom: 0.5rem;
}
.empty-desc {
    font-size: 0.85rem;
    color: var(--text-tertiary);
    max-width: 440px;
    line-height: 1.7;
}
.feature-pills {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
    justify-content: center;
    margin-top: 1.75rem;
}
.pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.35rem 0.85rem;
    border-radius: 100px;
    font-size: 0.7rem;
    font-weight: 500;
    border: 1px solid;
}
.pill-purple { background: var(--accent-muted); color: var(--accent-primary); border-color: rgba(109,92,255,0.2); }
.pill-cyan   { background: var(--cyan-muted);   color: var(--cyan);           border-color: rgba(34,211,238,0.2); }
.pill-green  { background: var(--green-muted);  color: var(--green);          border-color: rgba(52,211,153,0.2); }
.pill-amber  { background: var(--amber-muted);  color: var(--amber);          border-color: rgba(251,191,36,0.2); }
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    background: var(--bg-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 3px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-tertiary) !important;
    font-weight: 500 !important;
    font-size: 0.8rem !important;
    padding: 0.5rem 1rem !important;
}
.stTabs [aria-selected="true"] {
    background: var(--bg-elevated) !important;
    color: var(--text-primary) !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# ─── Session State Init ─────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "pipeline_done": False,
    "pipeline_steps": {},
    "collection_name": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def _step_css(steps: dict, key: str) -> str:
    state = steps.get(key, "pending")
    if state == "active":
        return "step-active"
    if state == "done":
        return "step-done"
    return "step-pending"


def _render_step(label: str, key: str, icon: str) -> None:
    ind = _step_css(st.session_state.pipeline_steps, key)
    st.markdown(
        f'<div class="step-item">'
        f'  <div class="step-indicator {ind}"></div>'
        f'  <span>{escape_text(icon)}  {escape_text(label)}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )


# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="logo-block">'
        '  <div class="logo-icon">◎</div>'
        "  <div>"
        '    <div class="logo-text">MeetingMind</div>'
        '    <div class="logo-tag">AI Video &amp; Meeting Intelligence</div>'
        "  </div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown('<div class="section-label">Source</div>', unsafe_allow_html=True)
    input_mode = st.radio(
        "Input Source",
        options=["Upload File", "YouTube URL"],
        horizontal=True,
        label_visibility="collapsed",
    )

    uploaded_file = None
    source_url = ""
    if input_mode == "Upload File":
        uploaded_file = st.file_uploader(
            "Upload audio or video",
            type=sorted(SUPPORTED_UPLOAD_EXTENSIONS),
            help="Upload a local meeting recording (.mp4, .mp3, .wav, .m4a, .webm, etc.).",
        )
    else:
        source_url = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
        )

    st.markdown('<div class="section-label">Transcription</div>', unsafe_allow_html=True)
    local_whisper_installed = importlib.util.find_spec("whisper") is not None
    backend_options = ["groq", "local"] if local_whisper_installed else ["groq"]
    backend = st.selectbox(
        "STT Backend",
        options=backend_options,
        format_func=lambda x: (
            "Groq Whisper API (Cloud)" if x == "groq" else "Local Whisper (Offline)"
        ),
    )
    language = st.selectbox(
        "Audio Language",
        options=["auto", "english", "hindi", "spanish", "french", "german"],
        index=1,
        format_func=lambda x: "Auto-detect" if x == "auto" else x.title(),
    )

    run_btn = st.button("◎  Analyse Video", use_container_width=True)

    if st.session_state.pipeline_done:
        st.markdown("---")
        st.markdown('<div class="section-label">Pipeline Status</div>', unsafe_allow_html=True)
        pipeline_labels = [
            ("audio", "🔊", "Audio Extraction"),
            ("transcript", "📝", "Transcription"),
            ("title", "✦", "Title Generation"),
            ("summary", "◧", "Summarisation"),
            ("extract", "⊕", "Insight Extraction"),
            ("rag", "◉", "RAG Index"),
        ]
        for step_key, icon, label in pipeline_labels:
            _render_step(label, step_key, icon)

    st.markdown("---")
    st.markdown(
        '<div style="font-size:0.65rem;color:var(--text-tertiary);line-height:1.6">'
        "  MeetingMind · Streamlit · Whisper · LangChain · Groq · Chroma"
        "</div>",
        unsafe_allow_html=True,
    )

# ─── Main Content Area ──────────────────────────────────────────────────────────
st.markdown(
    '<div style="margin-bottom:0.25rem">'
    '  <span style="font-size:1.75rem;font-weight:800;letter-spacing:-0.03em;color:var(--text-primary)">'
    "    MeetingMind Intelligence"
    "  </span>"
    "</div>"
    '<div style="font-size:0.8rem;color:var(--text-tertiary);margin-bottom:1rem">'
    "  Transcribe, summarise, extract structured insights, and chat with your video content"
    "</div>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Run Pipeline ────────────────────────────────────────────────────────────────
if run_btn:
    has_upload = input_mode == "Upload File" and uploaded_file is not None
    has_url = input_mode == "YouTube URL" and bool(source_url.strip())

    if not has_upload and not has_url:
        st.error("**No input provided.** Upload a media file or enter a YouTube URL in the sidebar.")
    else:
        if st.session_state.collection_name:
            delete_collection(st.session_state.collection_name)
            st.session_state.collection_name = None

        st.session_state.pipeline_done = False
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {}

        def update_step(step_key: str, state: str) -> None:
            st.session_state.pipeline_steps[step_key] = state

        chunks: list[str] = []
        try:
            with st.status("🔄 Processing your media…", expanded=True) as status:
                st.write("**Step 1/6** — Extracting & chunking audio…")
                update_step("audio", "active")
                chunks = process_input(
                    source=source_url if has_url else None,
                    uploaded_file=uploaded_file if has_upload else None,
                )
                update_step("audio", "done")

                st.write("**Step 2/6** — Transcribing speech…")
                update_step("transcript", "active")
                lang_arg = None if language == "auto" else language
                transcript = transcribe_all(chunks, language=lang_arg, backend=backend)
                update_step("transcript", "done")

                st.write("**Step 3/6** — Generating title…")
                update_step("title", "active")
                title = generate_title(transcript)
                update_step("title", "done")

                st.write("**Step 4/6** — Summarising content…")
                update_step("summary", "active")
                summary = summarize(transcript)
                update_step("summary", "done")

                st.write("**Step 5/6** — Extracting action items, decisions & questions…")
                update_step("extract", "active")
                action_items = extract_action_items(transcript)
                decisions = extract_key_decisions(transcript)
                questions = extract_questions(transcript)
                update_step("extract", "done")

                st.write("**Step 6/6** — Building isolated RAG search index…")
                update_step("rag", "active")
                rag_session = build_rag_chain(transcript)
                update_step("rag", "done")

                status.update(label="✅ Analysis complete!", state="complete", expanded=False)

            st.session_state.collection_name = rag_session.collection_name
            st.session_state.result = {
                "title": title,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
                "rag_session": rag_session,
            }
            st.session_state.pipeline_done = True
            time.sleep(0.2)
            st.rerun()
        except Exception as exc:
            for k in ["audio", "transcript", "title", "summary", "extract", "rag"]:
                if st.session_state.pipeline_steps.get(k) == "active":
                    st.session_state.pipeline_steps[k] = "pending"
            st.error(f"**Pipeline failed:** {exc}")
        finally:
            if chunks:
                cleanup_audio_artifacts(chunks)

# ── Results View ────────────────────────────────────────────────────────────────
if st.session_state.result:
    r = st.session_state.result

    banner_col, export_col = st.columns([5, 1], vertical_alignment="center")
    with banner_col:
        st.markdown(
            f'<div class="title-banner">'
            f'  <div class="title-banner-label">Session Title</div>'
            f'  <div class="title-banner-text">{escape_text(r["title"])}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with export_col:
        st.download_button(
            label="Export .md",
            data=build_markdown_report(r),
            file_name="meetingmind_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    n_actions = count_items(r["action_items"])
    n_decisions = count_items(r["key_decisions"])
    n_questions = count_items(r["open_questions"])
    word_count = len(r["transcript"].split())

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        st.markdown(
            '<div class="metric-card">'
            '  <div class="metric-icon metric-icon-purple">📝</div>'
            '  <div class="metric-label">Transcript Words</div>'
            f'  <div class="metric-value">{word_count:,}</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            '<div class="metric-card">'
            '  <div class="metric-icon metric-icon-green">✅</div>'
            '  <div class="metric-label">Action Items</div>'
            f'  <div class="metric-value">{n_actions}</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            '<div class="metric-card">'
            '  <div class="metric-icon metric-icon-cyan">🔑</div>'
            '  <div class="metric-label">Key Decisions</div>'
            f'  <div class="metric-value">{n_decisions}</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            '<div class="metric-card">'
            '  <div class="metric-icon metric-icon-amber">❓</div>'
            '  <div class="metric-label">Open Questions</div>'
            f'  <div class="metric-value">{n_questions}</div>'
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)

    tab_summary, tab_insights, tab_transcript, tab_chat = st.tabs(
        ["◧  Summary", "⊕  Insights", "📝  Transcript", "💬  Chat"]
    )

    with tab_summary:
        st.markdown(
            '<div class="content-card">'
            '  <div class="content-card-header">'
            '    <div class="content-card-icon metric-icon-purple">◧</div>'
            '    <div class="content-card-title">Executive Summary</div>'
            "  </div>"
            f'  <div class="content-card-body">{render_safe_markdown_html(r["summary"])}</div>'
            "</div>",
            unsafe_allow_html=True,
        )

    with tab_insights:
        i1, i2, i3 = st.columns(3, gap="medium")
        with i1:
            st.markdown(
                '<div class="content-card">'
                '  <div class="content-card-header">'
                '    <div class="content-card-icon metric-icon-green">✅</div>'
                '    <div class="content-card-title">Action Items</div>'
                "  </div>"
                f'  <div class="content-card-body">{render_safe_markdown_html(r["action_items"])}</div>'
                "</div>",
                unsafe_allow_html=True,
            )
        with i2:
            st.markdown(
                '<div class="content-card">'
                '  <div class="content-card-header">'
                '    <div class="content-card-icon metric-icon-cyan">🔑</div>'
                '    <div class="content-card-title">Key Decisions</div>'
                "  </div>"
                f'  <div class="content-card-body">{render_safe_markdown_html(r["key_decisions"])}</div>'
                "</div>",
                unsafe_allow_html=True,
            )
        with i3:
            st.markdown(
                '<div class="content-card">'
                '  <div class="content-card-header">'
                '    <div class="content-card-icon metric-icon-amber">❓</div>'
                '    <div class="content-card-title">Open Questions</div>'
                "  </div>"
                f'  <div class="content-card-body">{render_safe_markdown_html(r["open_questions"])}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

    with tab_transcript:
        st.markdown(
            '<div class="content-card">'
            '  <div class="content-card-header">'
            '    <div class="content-card-icon metric-icon-purple">📝</div>'
            '    <div class="content-card-title">Full Transcript</div>'
            f'    <span style="margin-left:auto;font-size:0.7rem;color:var(--text-tertiary)">{word_count:,} words</span>'
            "  </div>"
            f'  <div class="transcript-box">{escape_text(r["transcript"])}</div>'
            "</div>",
            unsafe_allow_html=True,
        )

    with tab_chat:
        st.markdown(
            '<div style="margin-bottom:1rem">'
            '  <span style="font-size:0.8rem;color:var(--text-tertiary)">'
            "    Ask questions grounded strictly in this video's transcript."
            "  </span>"
            "</div>",
            unsafe_allow_html=True,
        )

        for msg in st.session_state.chat_history:
            avatar = "🧑‍💻" if msg["role"] == "user" else "🤖"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])

        if user_input := st.chat_input("Ask anything about this meeting…"):
            cleaned_q = user_input.strip()
            if cleaned_q:
                st.session_state.chat_history.append({"role": "user", "content": cleaned_q})
                with st.chat_message("user", avatar="🧑‍💻"):
                    st.markdown(cleaned_q)

                with st.chat_message("assistant", avatar="🤖"):
                    with st.spinner("Thinking…"):
                        answer = ask_question(r["rag_session"], cleaned_q)
                    st.markdown(answer)

                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                st.rerun()

        if st.session_state.chat_history:
            if st.button("Clear conversation", type="secondary"):
                st.session_state.chat_history = []
                st.rerun()
else:
    st.markdown(
        '<div class="empty-state">'
        '  <div class="empty-icon">◎</div>'
        '  <div class="empty-title">Ready to Analyse</div>'
        '  <div class="empty-desc">'
        "    Upload a video/audio file or paste a YouTube URL in the sidebar and click"
        "    <strong>Analyse Video</strong> to get started."
        "  </div>"
        '  <div class="feature-pills">'
        '    <span class="pill pill-purple">◎ Whisper Transcription</span>'
        '    <span class="pill pill-cyan">◧ Map-Reduce Summary</span>'
        '    <span class="pill pill-green">⊕ Insight Extraction</span>'
        '    <span class="pill pill-amber">💬 Isolated RAG Chat</span>'
        "  </div>"
        "</div>",
        unsafe_allow_html=True,
    )
