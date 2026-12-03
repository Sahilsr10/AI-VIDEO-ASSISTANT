"""Unit tests for UI counting, HTML escaping, and safe Markdown rendering."""

import unittest

from utils.ui_helpers import (
    build_markdown_report,
    count_items,
    escape_text,
    render_safe_markdown_html,
)


class UIHelpersTests(unittest.TestCase):
    def test_count_items_returns_zero_for_empty_and_sentinels(self) -> None:
        self.assertEqual(count_items(""), 0)
        self.assertEqual(count_items("   \n  "), 0)
        self.assertEqual(count_items("No action items found."), 0)
        self.assertEqual(count_items("No key decisions found."), 0)
        self.assertEqual(count_items("No open questions found."), 0)
        self.assertEqual(count_items("Everything looks good, no issues."), 0)

    def test_count_items_counts_bullets_and_numbered_lists(self) -> None:
        bullets = "- First item\n* Second item\n• Third item"
        self.assertEqual(count_items(bullets), 3)

        numbered = "\n".join(f"{i}. Task {i}" for i in range(1, 12))
        self.assertEqual(count_items(numbered), 11)

    def test_render_safe_markdown_html_escapes_html_and_renders_lists(self) -> None:
        raw = (
            "1. **Review PR** with <script>alert('xss')</script>\n"
            "2. Ship `v2.0` release\n"
            "- Follow up item"
        )
        rendered = render_safe_markdown_html(raw)
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;", rendered)
        self.assertIn("<ol>", rendered)
        self.assertIn("<ul>", rendered)
        self.assertIn("<strong>Review PR</strong>", rendered)
        self.assertIn("<code>v2.0</code>", rendered)

    def test_escape_text_and_report_builder(self) -> None:
        self.assertEqual(escape_text('<b>"Hi"</b>'), "&lt;b&gt;&quot;Hi&quot;&lt;/b&gt;")
        report = build_markdown_report(
            {
                "title": "Weekly Sync",
                "summary": "- Discussed roadmap",
                "action_items": "No action items found.",
                "key_decisions": "1. Ship Friday",
                "open_questions": "No open questions found.",
                "transcript": "Hello team.",
            }
        )
        self.assertIn("# Weekly Sync", report)
        self.assertIn("1. Ship Friday", report)


if __name__ == "__main__":
    unittest.main()
