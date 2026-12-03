"""Unit tests for dynamic environment config and transcription backends."""

import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from core.config import get_transcription_backend, get_whisper_model_name
from core.transcriber import transcribe_all


class ConfigAndTranscriberTests(unittest.TestCase):
    def test_whisper_model_reads_env_dynamically(self) -> None:
        with patch.dict(os.environ, {"WHISPER_MODEL": "medium"}):
            self.assertEqual(get_whisper_model_name(), "medium")
        with patch.dict(os.environ, {"WHISPER_MODEL": "tiny"}):
            self.assertEqual(get_whisper_model_name(), "tiny")

    def test_transcription_backend_defaults_safely(self) -> None:
        with patch.dict(os.environ, {"TRANSCRIPTION_BACKEND": "invalid"}):
            self.assertEqual(get_transcription_backend(), "groq")
        with patch.dict(os.environ, {"TRANSCRIPTION_BACKEND": "local"}):
            self.assertEqual(get_transcription_backend(), "local")

    def test_transcribe_all_groq_backend_joins_chunks(self) -> None:
        fake_client = MagicMock()
        fake_client.audio.transcriptions.create.side_effect = ["Hello world.", "Second part."]
        fake_groq_module = types.SimpleNamespace(Groq=MagicMock(return_value=fake_client))

        with tempfile.NamedTemporaryFile(suffix=".wav") as f1, tempfile.NamedTemporaryFile(
            suffix=".wav"
        ) as f2:
            with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), patch.dict(
                sys.modules, {"groq": fake_groq_module}
            ):
                result = transcribe_all([f1.name, f2.name], language="english", backend="groq")

        self.assertEqual(result, "Hello world. Second part.")
        self.assertEqual(fake_client.audio.transcriptions.create.call_count, 2)

    def test_transcribe_all_local_backend_uses_configured_model(self) -> None:
        fake_model = MagicMock()
        fake_model.transcribe.side_effect = [{"text": "Local chunk one."}]
        fake_whisper = types.SimpleNamespace(load_model=MagicMock(return_value=fake_model))

        with tempfile.NamedTemporaryFile(suffix=".wav") as f1:
            with patch.dict(os.environ, {"WHISPER_MODEL": "base"}), patch.dict(
                sys.modules, {"whisper": fake_whisper}
            ), patch("core.transcriber._loaded_models", {}):
                result = transcribe_all([f1.name], language="english", backend="local")

        self.assertEqual(result, "Local chunk one.")
        fake_whisper.load_model.assert_called_once_with("base")

    def test_transcribe_all_empty_chunks_raises(self) -> None:
        with self.assertRaises(ValueError):
            transcribe_all([])


if __name__ == "__main__":
    unittest.main()
