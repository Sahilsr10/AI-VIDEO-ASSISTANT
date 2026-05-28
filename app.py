import streamlit as st
import time
from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question
load_dotenv()
# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MeetingLens — AI Video Intelligence",
    page_icon="◎",
    layout="wide",
    initial_sidebar_state="expanded",
)
# ─── Design System CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');
/* ── Design Tokens ── */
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
    --red:         #f87171;
    --red-muted:   rgba(248,113,113,0.10);
    --text-primary:    #fafafa;
    --text-secondary:  #a1a1aa;
    --text-tertiary:   #71717a;
    --text-inverse:    #09090b;
    --radius-sm: 6px;
    --radius-md: 10px;
    --radius-lg: 14px;
    --radius-xl: 20px;
    --shadow-sm: 0 1px 2px rgba(0,0,0,0.3);
    --shadow-md: 0 4px 12px rgba(0,0,0,0.4);
    --shadow-lg: 0 8px 30px rgba(0,0,0,0.5);
    --shadow-glow: 0 0 40px rgba(109,92,255,0.15);
    --transition-fast: 150ms cubic-bezier(0.4,0,0.2,1);
    --transition-base: 250ms cubic-bezier(0.4,0,0.2,1);
    --transition-slow: 400ms cubic-bezier(0.4,0,0.2,1);
}
/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}
.stApp {
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}
/* Subtle dot grid background */
.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image: radial-gradient(rgba(255,255,255,0.03) 1px, transparent 1px);
    background-size: 24px 24px;
    pointer-events: none;
    z-index: 0;
}
/* ── Typography ── */
h1 { font-weight: 800 !important; letter-spacing: -0.03em !important; color: var(--text-primary) !important; }
h2 { font-weight: 700 !important; letter-spacing: -0.02em !important; color: var(--text-primary) !important; }
h3 { font-weight: 600 !important; letter-spacing: -0.01em !important; color: var(--text-primary) !important; }
p, li, span { color: var(--text-secondary) !important; }
/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border-subtle) !important;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown span,
section[data-testid="stSidebar"] label {
    color: var(--text-secondary) !important;
}
/* ── Logo Block ── */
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
/* ── Section Label ── */
.section-label {
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-tertiary);
    margin: 1.25rem 0 0.5rem 0;
}
/* ── Divider ── */
hr {
    border: none !important;
    border-top: 1px solid var(--border-subtle) !important;
    margin: 1.25rem 0 !important;
}
/* ── Input Fields ── */
.stTextInput > div > div > input,
.stSelectbox > div > div,
.stTextArea textarea {
    background: var(--bg-tertiary) !important;
    border: 1px solid var(--border-default) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.85rem !important;
    padding: 0.6rem 0.75rem !important;
    transition: border-color var(--transition-fast), box-shadow var(--transition-fast) !important;
}
.stTextInput > div > div > input:focus,
.stTextArea textarea:focus {
    border-color: var(--accent-primary) !important;
    box-shadow: 0 0 0 3px var(--accent-muted) !important;
    outline: none !important;
}
.stTextInput > div > div > input::placeholder {
    color: var(--text-tertiary) !important;
    font-size: 0.8rem !important;
}
label {
    font-size: 0.75rem !important;
    font-weight: 500 !important;
    color: var(--text-tertiary) !important;
    letter-spacing: 0.02em !important;
}
/* ── Primary Button ── */
.stButton > button {
    background: var(--accent-primary) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: var(--radius-md) !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.01em !important;
    padding: 0.55rem 1.25rem !important;
    transition: all var(--transition-fast) !important;
    box-shadow: var(--shadow-sm) !important;
}
.stButton > button:hover {
    background: var(--accent-hover) !important;
    box-shadow: var(--shadow-md), 0 0 20px var(--accent-glow) !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}
/* Secondary / tertiary button */
.stButton > button[kind="secondary"] {
    background: var(--bg-tertiary) !important;
    border: 1px solid var(--border-default) !important;
    color: var(--text-secondary) !important;
}
.stButton > button[kind="secondary"]:hover {
    background: var(--bg-hover) !important;
    border-color: var(--border-strong) !important;
    color: var(--text-primary) !important;
    box-shadow: var(--shadow-sm) !important;
}
/* ── Metric Card ── */
.metric-card {
    background: var(--bg-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-lg);
    padding: 1.25rem 1.5rem;
    transition: border-color var(--transition-base), box-shadow var(--transition-base);
    position: relative;
    overflow: hidden;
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
/* ── Content Card ── */
.content-card {
    background: var(--bg-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    transition: border-color var(--transition-base), box-shadow var(--transition-base);
    height: 100%;
}
.content-card:hover {
    border-color: var(--border-strong);
    box-shadow: var(--shadow-sm);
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
    letter-spacing: -0.01em;
}
.content-card-body {
    font-size: 0.85rem;
    line-height: 1.75;
    color: var(--text-secondary);
}
.content-card-body ul {
    padding-left: 1rem;
    margin: 0;
}
.content-card-body li {
    margin-bottom: 0.3rem;
    color: var(--text-secondary);
}
/* ── Title Banner ── */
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
/* ── Transcript Box ── */
.transcript-box {
    background: var(--bg-tertiary);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 1.25rem;
    font-size: 0.82rem;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.85;
    max-height: 350px;
    overflow-y: auto;
    color: var(--text-secondary);
    white-space: pre-wrap;
    word-break: break-word;
}
/* ── Pipeline Steps ── */
.step-item {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.55rem 0.75rem;
    border-radius: var(--radius-sm);
    margin-bottom: 2px;
    font-size: 0.78rem;
    color: var(--text-secondary);
    transition: background var(--transition-fast);
}
.step-item:hover {
    background: var(--bg-tertiary);
}
.step-indicator {
    width: 7px; height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
    transition: all var(--transition-fast);
}
.step-active  { background: var(--accent-primary); box-shadow: 0 0 8px var(--accent-glow); animation: step-pulse 1.8s ease-in-out infinite; }
.step-done    { background: var(--green); box-shadow: 0 0 4px var(--green-muted); }
.step-pending { background: var(--bg-hover); border: 1px solid var(--border-default); }
@keyframes step-pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%      { opacity: 0.5; transform: scale(0.85); }
}
.step-label {
    color: var(--text-secondary);
    font-weight: 500;
}
.step-active-label { color: var(--text-primary) !important; }
.step-done-label   { color: var(--text-tertiary); }
/* ── Chat ── */
[data-testid="stChatMessage"] {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-lg) !important;
    padding: 1rem 1.25rem !important;
    margin-bottom: 0.5rem !important;
}
[data-testid="stChatInput"] > div {
    background: var(--bg-tertiary) !important;
    border: 1px solid var(--border-default) !important;
    border-radius: var(--radius-md) !important;
}
[data-testid="stChatInput"] textarea {
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
}
/* ── Empty State ── */
.empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 6rem 2rem;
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
    letter-spacing: -0.02em;
}
.empty-desc {
    font-size: 0.85rem;
    color: var(--text-tertiary);
    max-width: 420px;
    line-height: 1.7;
}
/* ── Feature Pills ── */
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
    letter-spacing: 0.02em;
    border: 1px solid;
    transition: all var(--transition-fast);
}
.pill:hover { transform: translateY(-1px); }
.pill-purple { background: var(--accent-muted); color: var(--accent-primary); border-color: rgba(109,92,255,0.2); }
.pill-cyan   { background: var(--cyan-muted);   color: var(--cyan);           border-color: rgba(34,211,238,0.2); }
.pill-green  { background: var(--green-muted);   color: var(--green);          border-color: rgba(52,211,153,0.2); }
.pill-amber  { background: var(--amber-muted);   color: var(--amber);          border-color: rgba(251,191,36,0.2); }
/* ── Tabs ── */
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
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.8rem !important;
    padding: 0.5rem 1rem !important;
    border: none !important;
    transition: all var(--transition-fast) !important;
}
.stTabs [aria-selected="true"] {
    background: var(--bg-elevated) !important;
    color: var(--text-primary) !important;
    box-shadow: var(--shadow-sm) !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}
/* ── Expander ── */
.streamlit-expanderHeader {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
}
/* ── Progress ── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, var(--accent-primary), var(--cyan)) !important;
    border-radius: 100px !important;
}
/* ── Status widget ── */
[data-testid="stStatusWidget"] {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border-subtle) !important;
}
/* ── Alert boxes ── */
.stAlert {
    border-radius: var(--radius-md) !important;
    border: 1px solid var(--border-subtle) !important;
}
/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border-default); border-radius: 100px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-tertiary); }
/* ── Header hide (optional, for cleaner look) ── */
header[data-testid="stHeader"] {
    background: transparent !important;
}
/* ── Markdown in results ── */
[data-testid="stMarkdownContainer"] p {
    color: var(--text-secondary) !important;
    line-height: 1.7 !important;
}
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
    color: var(--text-primary) !important;
}
</style>
""", unsafe_allow_html=True)
# ─── Session State Init ─────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "processing": False,
    "pipeline_done": False,
    "pipeline_steps": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = default
# ─── Helpers ─────────────────────────────────────────────────────────────────────
def step_css(steps: dict, key: str) -> tuple[str, str]:
    """Return (indicator_class, label_class) for a pipeline step."""
    s = steps.get(key, "pending")
    if s == "active":
        return "step-active", "step-active-label"
    if s == "done":
        return "step-done", "step-done-label"
    return "step-pending", ""
def render_step(label: str, key: str, icon: str):
    ind, lbl = step_css(st.session_state.pipeline_steps, key)
    st.markdown(
        f'<div class="step-item">'
        f'  <div class="step-indicator {ind}"></div>'
        f'  <span class="step-label {lbl}">{icon}  {label}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
def count_items(text: str) -> int:
    """Rough count of bullet/numbered items in generated text."""
    if not text:
        return 0
    return max(1, sum(1 for line in text.splitlines() if line.strip().startswith(("-", "•", "*")) or (len(line.strip()) > 1 and line.strip()[0].isdigit() and line.strip()[1] in ".)")))
# ─── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo
    st.markdown(
        '<div class="logo-block">'
        '  <div class="logo-icon">◎</div>'
        '  <div>'
        '    <div class="logo-text">MeetingLens</div>'
        '    <div class="logo-tag">AI Video Intelligence</div>'
        '  </div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    # Input section
    st.markdown('<div class="section-label">Source</div>', unsafe_allow_html=True)
    source = st.text_input(
        "Video Input",
        placeholder="https://youtube.com/watch?v=… or /path/to/file.mp4",
        label_visibility="collapsed",
    )
    st.markdown(
        '<div style="display:flex;align-items:center;gap:0.4rem;margin:0.5rem 0 1.25rem 0">'
        '  <span style="font-size:0.7rem;color:var(--text-tertiary)">🎙️ Whisper  ·  English  ·  Auto-detect</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    language = "english"
    run_btn = st.button("◎  Analyse Video", use_container_width=True)
    # Pipeline status (only when done)
    if st.session_state.pipeline_done:
        st.markdown("---")
        st.markdown('<div class="section-label">Pipeline Status</div>', unsafe_allow_html=True)
        steps = [
            ("audio",      "🔊", "Audio Extraction"),
            ("transcript", "📝", "Transcription"),
            ("title",      "✦",  "Title Generation"),
            ("summary",    "◧",  "Summarisation"),
            ("extract",    "⊕",  "Entity Extraction"),
            ("rag",        "◉",  "RAG Index"),
        ]
        for key, icon, label in steps:
            render_step(label, key, icon)
    # Footer
    st.markdown("---")
    st.markdown(
        '<div style="font-size:0.65rem;color:var(--text-tertiary);line-height:1.6">'
        '  Built with Streamlit · Whisper · LangChain<br>'
        '  <span style="opacity:0.5">v2.0</span>'
        '</div>',
        unsafe_allow_html=True,
    )
# ─── Main Content Area ──────────────────────────────────────────────────────────
# Page header
header_col1, header_col2 = st.columns([4, 1])
with header_col1:
    st.markdown(
        '<div style="margin-bottom:0.25rem">'
        '  <span style="font-size:1.75rem;font-weight:800;letter-spacing:-0.03em;color:var(--text-primary) !important">'
        '    Meeting Intelligence'
        '  </span>'
        '</div>'
        '<div style="font-size:0.8rem;color:var(--text-tertiary);margin-bottom:1rem">'
        '  Transcribe, summarise, and interact with your video content'
        '</div>',
        unsafe_allow_html=True,
    )
st.markdown("---")
# ── Run Pipeline ─────────────────────────────────────────────────────────────────
if run_btn:
    if not source.strip():
        st.error("**No input provided.** Enter a YouTube URL or local file path in the sidebar.")
    else:
        st.session_state.pipeline_done = False
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {}
        def update_step(key, state):
            st.session_state.pipeline_steps[key] = state
        try:
            with st.status("🔄 Processing your video…", expanded=True) as status:
                st.write("**Step 1/6** — Extracting audio…")
                update_step("audio", "active")
                chunks = process_input(source)
                update_step("audio", "done")
                st.write("**Step 2/6** — Transcribing with Whisper…")
                update_step("transcript", "active")
                transcript = transcribe_all(chunks, language)
                update_step("transcript", "done")
                st.write("**Step 3/6** — Generating title…")
                update_step("title", "active")
                title = generate_title(transcript)
                update_step("title", "done")
                st.write("**Step 4/6** — Summarising content…")
                update_step("summary", "active")
                summary = summarize(transcript)
                update_step("summary", "done")
                st.write("**Step 5/6** — Extracting insights…")
                update_step("extract", "active")
                action_items = extract_action_items(transcript)
                decisions    = extract_key_decisions(transcript)
                questions    = extract_questions(transcript)
                update_step("extract", "done")
                st.write("**Step 6/6** — Building search index…")
                update_step("rag", "active")
                rag_chain = build_rag_chain(transcript)
                update_step("rag", "done")
                status.update(label="✅ Analysis complete!", state="complete", expanded=False)
            st.session_state.result = {
                "title": title,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
                "rag_chain": rag_chain,
            }
            st.session_state.pipeline_done = True
            time.sleep(0.4)
            st.rerun()
        except Exception as e:
            for k in ["audio", "transcript", "title", "summary", "extract", "rag"]:
                if st.session_state.pipeline_steps.get(k) == "active":
                    st.session_state.pipeline_steps[k] = "pending"
            st.error(f"**Pipeline failed:** {e}")
# ── Results ──────────────────────────────────────────────────────────────────────
if st.session_state.result:
    r = st.session_state.result
    # ── Title Banner ──
    st.markdown(
        f'<div class="title-banner">'
        f'  <div class="title-banner-label">Session Title</div>'
        f'  <div class="title-banner-text">{r["title"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    # ── Quick Metrics ──
    n_actions   = count_items(r["action_items"])
    n_decisions = count_items(r["key_decisions"])
    n_questions = count_items(r["open_questions"])
    word_count  = len(r["transcript"].split())
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        st.markdown(
            '<div class="metric-card">'
            '  <div class="metric-icon metric-icon-purple">📝</div>'
            '  <div class="metric-label">Transcript Words</div>'
            f'  <div class="metric-value">{word_count:,}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            '<div class="metric-card">'
            '  <div class="metric-icon metric-icon-green">✅</div>'
            '  <div class="metric-label">Action Items</div>'
            f'  <div class="metric-value">{n_actions}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            '<div class="metric-card">'
            '  <div class="metric-icon metric-icon-cyan">🔑</div>'
            '  <div class="metric-label">Key Decisions</div>'
            f'  <div class="metric-value">{n_decisions}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            '<div class="metric-card">'
            '  <div class="metric-icon metric-icon-amber">❓</div>'
            '  <div class="metric-label">Open Questions</div>'
            f'  <div class="metric-value">{n_questions}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)
    # ── Tabbed Content ──
    tab_summary, tab_insights, tab_transcript, tab_chat = st.tabs([
        "◧  Summary",
        "⊕  Insights",
        "📝  Transcript",
        "💬  Chat",
    ])
    # ─ Summary Tab ─
    with tab_summary:
        st.markdown(
            f'<div class="content-card">'
            f'  <div class="content-card-header">'
            f'    <div class="content-card-icon metric-icon-purple">◧</div>'
            f'    <div class="content-card-title">Executive Summary</div>'
            f'  </div>'
            f'  <div class="content-card-body">{r["summary"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    # ─ Insights Tab ─
    with tab_insights:
        i1, i2, i3 = st.columns(3, gap="medium")
        with i1:
            st.markdown(
                f'<div class="content-card">'
                f'  <div class="content-card-header">'
                f'    <div class="content-card-icon metric-icon-green">✅</div>'
                f'    <div class="content-card-title">Action Items</div>'
                f'  </div>'
                f'  <div class="content-card-body">{r["action_items"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with i2:
            st.markdown(
                f'<div class="content-card">'
                f'  <div class="content-card-header">'
                f'    <div class="content-card-icon metric-icon-cyan">🔑</div>'
                f'    <div class="content-card-title">Key Decisions</div>'
                f'  </div>'
                f'  <div class="content-card-body">{r["key_decisions"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with i3:
            st.markdown(
                f'<div class="content-card">'
                f'  <div class="content-card-header">'
                f'    <div class="content-card-icon metric-icon-amber">❓</div>'
                f'    <div class="content-card-title">Open Questions</div>'
                f'  </div>'
                f'  <div class="content-card-body">{r["open_questions"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    # ─ Transcript Tab ─
    with tab_transcript:
        st.markdown(
            f'<div class="content-card">'
            f'  <div class="content-card-header">'
            f'    <div class="content-card-icon metric-icon-purple">📝</div>'
            f'    <div class="content-card-title">Full Transcript</div>'
            f'    <span style="margin-left:auto;font-size:0.7rem;color:var(--text-tertiary)">{word_count:,} words</span>'
            f'  </div>'
            f'  <div class="transcript-box">{r["transcript"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
# ─ Chat Tab ─
    with tab_chat:
        st.markdown(
            '<div style="margin-bottom:1rem">'
            '  <span style="font-size:0.8rem;color:var(--text-tertiary)">'
            '    Ask questions about your meeting. Powered by RAG over the transcript.'
            '  </span>'
            '</div>',
            unsafe_allow_html=True,
        )

    # Display chat history
        for msg in st.session_state.chat_history:
            avatar = "🧑‍💻" if msg["role"] == "user" else "🤖"

            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])

    # Chat input
        if user_input := st.chat_input("Ask anything about this meeting…"):

        # Store + display user message
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_input
            })

            with st.chat_message("user", avatar="🧑‍💻"):
                st.markdown(user_input)

        # Generate assistant response
            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("Thinking…"):
                    answer = ask_question(
                        r["rag_chain"],
                        user_input.strip()
                    )

                st.markdown(answer)

        # Save assistant response
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer
            })

            st.rerun()

    # Clear conversation button
        if st.session_state.chat_history:
            if st.button("Clear conversation", type="secondary"):
                st.session_state.chat_history = []
                st.rerun()
else:
    # ── Empty State ──
    st.markdown(
        '<div class="empty-state">'
        '  <div class="empty-icon">◎</div>'
        '  <div class="empty-title">Ready to Analyse</div>'
        '  <div class="empty-desc">'
        '    Paste a YouTube URL or local file path in the sidebar and click'
        '    <strong> Analyse Video</strong> to get started.'
        '  </div>'
        '  <div class="feature-pills">'
        '    <span class="pill pill-purple">◎ Transcription</span>'
        '    <span class="pill pill-cyan">◧ Summarisation</span>'
        '    <span class="pill pill-green">⊕ Insight Extraction</span>'
        '    <span class="pill pill-amber">💬 RAG Chat</span>'
        '  </div>'
        '</div>',
        unsafe_allow_html=True,
    )
