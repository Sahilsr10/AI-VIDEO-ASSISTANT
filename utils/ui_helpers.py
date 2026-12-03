"""Pure formatting, escaping, and counting helpers for the MeetingMind UI."""

import html
import re

_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S")
_BULLET_RE = re.compile(r"^\s*[-*•]\s+(.*)$")
_NUMBERED_RE = re.compile(r"^\s*\d+[.)]\s+(.*)$")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_CODE_RE = re.compile(r"`([^`]+)`")
_EMPTY_SENTINEL_RE = re.compile(
    r"^\s*(?:no\s+(?:action\s+items|key\s+decisions|open\s+questions|items)\s+found\.?|"
    r"none\s+found\.?|n/?a)\s*$",
    re.IGNORECASE,
)


def escape_text(text: str) -> str:
    """HTML-escape plain text before embedding in HTML templates."""
    return html.escape(text or "", quote=True)


def count_items(text: str) -> int:
    """Count bulleted or numbered items in extracted text; return 0 when none are found."""
    if not text or not text.strip():
        return 0
    if _EMPTY_SENTINEL_RE.match(text.strip()):
        return 0
    return sum(1 for line in text.splitlines() if _LIST_ITEM_RE.match(line))


def _format_inline(escaped_line: str) -> str:
    """Convert escaped markdown bold and inline code spans into safe HTML tags."""
    formatted = _BOLD_RE.sub(r"<strong>\1</strong>", escaped_line)
    formatted = _CODE_RE.sub(r"<code>\1</code>", formatted)
    return formatted


def render_safe_markdown_html(text: str) -> str:
    """Escape raw HTML and render markdown lists and paragraphs into safe semantic HTML."""
    if not text or not text.strip():
        return "<p>No content available.</p>"

    escaped = html.escape(text.strip(), quote=True)
    html_parts: list[str] = []
    list_type: str | None = None

    def close_list() -> None:
        nonlocal list_type
        if list_type is not None:
            html_parts.append(f"</{list_type}>")
            list_type = None

    for raw_line in escaped.splitlines():
        line = raw_line.strip()
        if not line:
            close_list()
            continue

        bullet_match = _BULLET_RE.match(line)
        numbered_match = _NUMBERED_RE.match(line)

        if bullet_match:
            if list_type != "ul":
                close_list()
                list_type = "ul"
                html_parts.append("<ul>")
            html_parts.append(f"<li>{_format_inline(bullet_match.group(1))}</li>")
        elif numbered_match:
            if list_type != "ol":
                close_list()
                list_type = "ol"
                html_parts.append("<ol>")
            html_parts.append(f"<li>{_format_inline(numbered_match.group(1))}</li>")
        else:
            close_list()
            html_parts.append(f"<p>{_format_inline(line)}</p>")

    close_list()
    return "\n".join(html_parts)


def build_markdown_report(result: dict) -> str:
    """Format analysis results into a downloadable Markdown meeting report."""
    return (
        f"# {result.get('title', 'MeetingMind Report')}\n\n"
        f"## Executive Summary\n{result.get('summary', '')}\n\n"
        f"## Action Items\n{result.get('action_items', '')}\n\n"
        f"## Key Decisions\n{result.get('key_decisions', '')}\n\n"
        f"## Open Questions\n{result.get('open_questions', '')}\n\n"
        f"## Full Transcript\n{result.get('transcript', '')}\n"
    )
