"""Only general chat needs a remote provider. No real network, database or credentials."""
import os
import sys
import unittest
from io import StringIO
from unittest.mock import patch

import main


class QuestionGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict(os.environ, {"EMBEDDING_MODEL": "local-bm25"}, clear=True))
        self.enterContext(patch("dotenv.load_dotenv"))
        self.output = self.enterContext(patch("sys.stdout", new_callable=StringIO))
        self.enterContext(patch("sys.stderr", self.output))
        self.local = self.enterContext(patch("rag_agent.retrieval.indexing.load_local_docs"))
        self.web = self.enterContext(patch("rag_agent.retrieval.indexing.load_web_docs"))
        self.enterContext(patch("rag_agent.retrieval.indexing.split_docs", return_value=[object()]))
        self.build = self.enterContext(patch("rag_agent.retrieval.indexing.build_vector_store"))
        self.ask = self.enterContext(patch("rag_agent.assistant.coordinator.respond",
                                           return_value={"mode": "verified", "answer": "OK"}))

    def test_rejects_sensitive_and_oversized_questions_before_loading_sources(self) -> None:
        for stage, source, question in (
            ("agent", "local", "Check password=synthetic-input"),
            ("agent", "web", "x" * 2001),
            ("agent", "web", "/confidence password=synthetic-input"),
            ("offline", "local", "Check password=synthetic-input"),
            ("offline", "web", "x" * 2001),
            ("agent", "general", "Check password=synthetic-input"),
        ):
            argv = ["main.py", "--stage", stage, "--source", source, "--question", question]
            with self.subTest(stage=stage, source=source, length=len(question)), patch.object(sys, "argv", argv), \
                    patch("rag_agent.assistant.commands.command_reply") as command:
                with self.assertRaises(SystemExit) as rejection:
                    main.main()
                self.assertEqual(rejection.exception.code, 2)
                self.assertNotIn(question, self.output.getvalue())
                command.assert_not_called()
        self.assertNotIn("synthetic-input", self.output.getvalue())
        self.local.assert_not_called()
        self.web.assert_not_called()
        self.ask.assert_not_called()

    def test_accepts_a_trimmed_question_at_the_limit(self) -> None:
        question = "ế" * 2000
        argv = ["main.py", "--stage", "agent", "--source", "local", "--question", f"  {question}  "]
        with patch.object(sys, "argv", argv), patch("rag_agent.assistant.gemini.configured", return_value=True):
            self.assertEqual(main.main(), 0)
        self.ask.assert_called_once_with(self.build.return_value, question, offline=False)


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

