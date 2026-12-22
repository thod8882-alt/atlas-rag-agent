"""Chat routing: small talk, the calculator, and follow-up topics. No network, all synthetic."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rag_agent.assistant import chat
from rag_agent.assistant.followup import small_talk, standalone, topic
from rag_agent.retrieval.library import Library


def turns(*pairs):
    return [m for q, a in pairs for m in ({"role": "user", "content": q}, {"role": "assistant", "content": a})]


class CalculatorRoutingTests(TestCase):
    def test_dates_phone_numbers_and_ids_go_to_chat_not_the_calculator(self) -> None:
        with (patch.object(chat.gemini, "general_configured", return_value=True),
              patch.object(chat.gemini, "converse", return_value="That is Christmas Day.") as converse):
            for question in ("What is 12/25/2026?", "What is 2026-12-25?", "Call 0412-345-678", "Order 10-3-2"):
                with self.subTest(question=question):
                    self.assertEqual(chat.general_reply(question, [])["mode"], "general")
            self.assertEqual(converse.call_count, 4)

    def test_clear_arithmetic_still_stays_local(self) -> None:
        with patch.object(chat.gemini, "converse") as converse:
            for question, answer in (("What is 3/4?", "3/4 = 0.75"), ("Calculate 20 + 15", "20 + 15 = 35"),
                                     ("5 - 3 - 1", "5 - 3 - 1 = 1"), ("What is 15% of 240?", "15% of 240 = 36")):
                with self.subTest(question=question):
                    self.assertEqual(chat.general_reply(question, [])["answer"], answer)
            converse.assert_not_called()


class SmallTalkTests(TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.library = Library(root / "test.sqlite3", root)
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))

    def test_greetings_in_document_modes_get_a_local_reply_and_are_saved(self) -> None:
        with patch.object(chat, "respond") as respond:
            for question, source, words in (("hi!", "local", "Ask a question"), ("Xin chào", "web", "Xin chào"),
                                            ("Who are you?", "local", "Atlas"), ("cảm ơn bạn", "local", "Không có gì"),
                                            ("help", "local", "/help")):
                with self.subTest(question=question):
                    reply = chat.answer_question(self.library, question, source)
                    self.assertEqual(reply["mode"], "smalltalk")
                    self.assertIn(words, reply["answer"])
                    self.assertEqual(reply["sources"], [])
                    self.assertEqual(self.library.history(reply["chat_id"])[0]["content"], question)
            respond.assert_not_called()

    def test_chat_mode_lets_gemini_answer_small_talk_but_works_without_a_key(self) -> None:
        with patch.object(chat.gemini, "general_configured", return_value=False):
            self.assertEqual(chat.answer_question(self.library, "hello", "general")["mode"], "smalltalk")
        with (patch.object(chat.gemini, "general_configured", return_value=True),
              patch.object(chat.gemini, "converse", return_value="Hey! How can I help?") as converse):
            reply = chat.answer_question(self.library, "hello", "general")
        self.assertEqual((reply["mode"], reply["answer"]), ("general", "Hey! How can I help?"))
        converse.assert_called_once()

    def test_general_reply_with_a_credential_is_never_displayed_or_saved(self) -> None:
        token = "atlas_" + "x" * 43
        with (patch.object(chat.gemini, "general_configured", return_value=True),
              patch.object(chat.gemini, "converse", return_value="The code is " + token),
              self.assertRaisesRegex(ValueError, "credential") as blocked):
            chat.answer_question(self.library, "Explain this configuration", "general")
        self.assertNotIn(token, str(blocked.exception))
        self.assertFalse(self.library.list_chats())

    def test_a_greeting_with_a_question_is_a_question(self) -> None:
        for question in ("Hi, how do I stop the server?", "Thanks, and what is BM25?", "help me install BGE-M3",
                         "What is Atlas?", "ok so what does local-hybrid need"):
            with self.subTest(question=question):
                self.assertIsNone(small_talk(question))
                self.assertIsNone(chat.small_talk_reply(question))


class FollowupTopicTests(TestCase):
    def test_compound_nouns_stay_whole(self) -> None:
        self.assertEqual(topic("What is hybrid search?"), "hybrid search")
        self.assertEqual(topic("How do I train my own search model?"), "search model")
        self.assertEqual(topic("How do I start a new conversation?"), "conversation")

    def test_a_short_question_about_the_last_answer_keeps_the_topic_through_a_chain(self) -> None:
        history = turns(("How do I turn on BGE-M3 search?",
                         "Install requirements-bge.txt, run download_model.py --model bge-m3 and restart Atlas."))
        self.assertEqual(standalone("How big is the download?", history), "How big is the download BGE-M3?")
        history += turns(("How big is the download?", "About 586 MB."))
        self.assertIn("BGE-M3", standalone("Does it need a graphics card?", history))

    def test_records_and_glossary_followups(self) -> None:
        history = turns(("What ranking does local-semantic use?", "local-semantic ranking: embedding similarity."))
        self.assertEqual(standalone("And local-trained?", history), "What ranking does local-trained use?")
        history += turns(("And local-trained?", "local-trained ranking: learned weights."))
        self.assertEqual(standalone("Does that one work offline?", history), "Does local-trained work offline?")
        glossary = turns(("What is TF-IDF?", "TF-IDF: a keyword weighting."))
        self.assertEqual(standalone("What about hybrid search?", glossary), "What is hybrid search?")
        self.assertEqual(standalone("Tell me more", glossary), "What is TF-IDF?")
        vi = turns(("local-hybrid xếp hạng như thế nào?", "local-hybrid ranking: 55 percent keyword score."))
        self.assertEqual(standalone("Nó có cần cài thêm gì không?", vi), "local-hybrid có cần cài thêm gì không?")

    def test_an_unrelated_short_question_keeps_its_own_subject(self) -> None:
        history = turns(("How do I turn on BGE-M3 search?", "Install requirements-bge.txt and restart Atlas."))
        for question in ("How do I delete the conversation?", "Where are the uploads?", "How do I stop the server?"):
            with self.subTest(question=question):
                self.assertEqual(standalone(question, history), question)


class EnvironmentTests(TestCase):
    def test_no_key_in_the_environment_is_needed(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            self.assertEqual(chat.small_talk_reply("thanks!")["mode"], "smalltalk")
