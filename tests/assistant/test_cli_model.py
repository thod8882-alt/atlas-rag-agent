"""Only general chat needs a remote provider. No real network, database or credentials."""
import os
import sys
import unittest
from unittest.mock import patch

import main


class ModelRoutingTests(unittest.TestCase):
    def test_check_explains_a_missing_or_uncalibrated_trial_reranker(self) -> None:
        settings = {"ATLAS_CROSS_ENCODER_DIR": "output/models/trial", "ANSWER_LLM": "off"}
        with patch.dict(os.environ, settings, clear=True), patch("dotenv.load_dotenv"), \
                patch("rag_agent.retrieval.library.Library.read_folder", return_value=[]), \
                patch("rag_agent.retrieval.cross_encoder.reranker_ready", return_value=False) as ready, \
                patch("rag_agent.retrieval.cross_encoder.threshold", side_effect=ValueError("Run threshold")), \
                patch("builtins.print") as log:
            self.assertEqual(main.doctor(), 1)
            self.assertIn("ATLAS_CROSS_ENCODER_DIR", str(log.call_args_list))
            ready.return_value = True
            self.assertEqual(main.doctor(), 1)
            self.assertIn("Run threshold", str(log.call_args_list))
            os.environ["ATLAS_CROSS_ENCODER"] = "false"
            self.assertEqual(main.doctor(), 0)

    def test_local_quote_selector_starts_chat_on_my_files(self) -> None:
        with patch.dict(os.environ, {"ANSWER_LLM": "local", "GEMINI_API_KEY": ""}, clear=True), \
                patch("dotenv.load_dotenv"), patch("rag_agent.retrieval.library.Library"), \
                patch("rag_agent.llm.local.ready", return_value=True), \
                patch("rag_agent.assistant.chat.answer_question",
                      return_value={"chat_id": "1", "mode": "verified", "elapsed": 0, "answer": "yes"}) as ask, \
                patch.object(sys, "argv", ["main.py", "--stage", "chat"]), \
                patch("builtins.input", side_effect=["A question", "/exit"]), patch("builtins.print") as log:
            self.assertEqual(main.main(), 0)
            self.assertEqual(ask.call_args.args[2], "local")
            self.assertIn("Qwen", log.call_args_list[0].args[0])
            self.assertNotIn("Gemini", log.call_args_list[0].args[0])

    def test_check_explains_an_incomplete_local_export_even_with_chat_credentials(self) -> None:
        with patch.dict(os.environ, {"ANSWER_LLM": "local", "GEMINI_API_KEY": "example"}, clear=True), \
                patch("dotenv.load_dotenv"), patch("rag_agent.retrieval.library.Library.read_folder", return_value=[]), \
                patch("rag_agent.llm.local.ready", return_value=False), patch("builtins.print") as log:
            self.assertEqual(main.doctor(), 1)
            self.assertIn("finetune_llm.py", str(log.call_args_list))

