"""Bilingual practice with temporary single-user libraries."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from rag_agent.retrieval.library import Library
from rag_agent.tools.tutor import teach


class TutorTests(TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.library = Library(self.root / "test.sqlite3", self.root)

    def run_command(self, command: str) -> str:
        reply = teach("/tutor " + command, self.library)
        assert reply is not None
        return reply

    def test_tracking_requires_an_explicit_topic(self) -> None:
        for ordinary in ("", "tutor", "/tutoring math", "please /tutor math"):
            self.assertIsNone(teach(ordinary, self.library))
        for action in ("", "status", "hint", "answer 12", "unknown", "reset"):
            self.assertIn("/tutor math", self.run_command(action))
        with closing(sqlite3.connect(self.library.db_path)) as db:
            row = db.execute("SELECT name FROM sqlite_master WHERE name='tutor_progress'").fetchone()
            self.assertIsNone(row)

    def test_gap_feedback_and_adaptive_difficulty(self) -> None:
        self.assertIn("7 + 5 = ?", self.run_command("math"))
        self.assertIn("Multiplication", self.run_command("answer 12"))
        self.assertIn("Equations", self.run_command("answer 35"))
        self.assertIn("Addition • Level 2/3", self.run_command("answer 7"))
        previous = self.run_command("math")
        retry = self.run_command("answer -1")
        self.assertIn("Worked solution", retry)
        self.assertIn("Addition • Level 1/3", retry)
        self.assertNotIn(previous, retry)
        self.assertIn("Addition  1/2  •  0/3", self.run_command("status"))

    def test_vector_exercises_require_matching_dimensions(self) -> None:
        original = self.run_command("linear algebra")
        self.assertIn("(1, 2) + (3, 4)", original)
        self.assertIn("coordinates", self.run_command("hint"))
        for invalid in ("answer", "answer ()", "answer 1", "answer 4,6,0", "answer a,b", "answer 4,6.1"):
            self.assertIn("two integers", self.run_command(invalid))
        self.assertEqual(self.run_command("linear algebra"), original)
        self.assertIn("Dot product", self.run_command("answer [4, 6]"))
        self.assertIn("Matrix × vector", self.run_command("answer 11"))
        self.assertIn("Vector addition • Level 2/3", self.run_command("answer (4,10)"))
        self.assertEqual(self.run_command("status").count("1/1"), 3)

    def test_resume_per_library_and_reset_only_active_topic(self) -> None:
        self.run_command("math")
        self.run_command("answer 12")
        self.run_command("linear algebra")
        self.run_command("answer 4,6")
        self.library = Library(self.library.db_path, self.root)
        self.assertIn("Dot product", self.run_command("hint"))
        self.assertIn("Multiplication", self.run_command("math"))
        self.assertIn("cleared", self.run_command("reset"))
        self.assertIn("/tutor math", self.run_command("status"))
        self.assertIn("7 + 5", self.run_command("math"))
        self.assertIn("Dot product", self.run_command("linear algebra"))
        self.library = Library(self.root / "another.sqlite3", self.root)
        self.assertIn("/tutor math", self.run_command("status"))
        self.assertIn("Vector addition", self.run_command("linear algebra"))

    def test_vietnamese_uses_same_progress_and_teaches_after_errors(self) -> None:
        self.assertIn("Phép cộng", self.run_command("toán"))
        self.assertIn("Tách số", self.run_command("gợi ý"))
        self.assertIn("Đúng!", self.run_command("trả lời 12"))
        self.assertIn("Phép cộng  1/1", self.run_command("tiến độ"))
        self.assertIn("Multiplication", self.run_command("math"))
        self.assertIn("Cộng vectơ", self.run_command("đại số tuyến tính"))
        lesson = self.run_command("trả lời 0,0")
        self.assertIn("Cách giải", lesson)
        self.assertIn("(1 + 3, 2 + 4) = (4, 6)", lesson)
        self.assertIn("Cộng vectơ  0/1", self.run_command("tiến độ"))
        self.assertIn("Đã xóa", self.run_command("đặt lại"))
