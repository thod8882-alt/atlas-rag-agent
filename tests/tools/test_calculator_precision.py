from unittest import TestCase
from unittest.mock import patch

from rag_agent.assistant.chat import general_reply
from rag_agent.tools.calculator import calculate


class CalculatorPrecisionTests(TestCase):
    def test_large_integer_output(self) -> None:
        self.assertEqual(calculate("999999999999999+0"), "999999999999999+0 = 999999999999999")
        self.assertEqual(calculate("-1000000000000000+1"), "-1000000000000000+1 = -999999999999999")

    def test_percentage_questions_stay_local(self) -> None:
        with patch("rag_agent.assistant.chat.gemini.converse") as request:
            for question, answer in [("What is 15% of 240?", "15% of 240 = 36"),
                                     ("Tính 15% của 240", "15% của 240 = 36"),
                                     ("12.5 % of -10", "12.5 % of -10 = -1.25")]:
                with self.subTest(question=question):
                    self.assertEqual(general_reply(question, []),
                                     {"answer": answer, "mode": "calculator", "sources": []})
            request.assert_not_called()

    def test_dates_phone_numbers_and_ids_are_not_calculations(self) -> None:
        # The My files path calls calculate() before searching, so these must return None, not raise.
        for question in ("What is 12/25/2026?", "2026-12-25", "Call 0412-345-678", "Order 10-3-2", "25/12/26"):
            with self.subTest(question=question):
                self.assertIsNone(calculate(question))
        for question, answer in (("3/4", "3/4 = 0.75"), ("10 - 3 - 2", "10 - 3 - 2 = 5"), ("100 / 8", "100 / 8 = 12.5")):
            with self.subTest(question=question):
                self.assertEqual(calculate(question), answer)

    def test_percentage_limits_and_modulo(self) -> None:
        self.assertEqual(calculate("17 % 5"), "17 % 5 = 2")
        self.assertIsNone(calculate("15% of customers"))
        self.assertIsNone(calculate("15% of open('file')"))
        for question in ["0% of 1000000000000001", "200% of 1000000000000000", "1% of " + "0" * 240]:
            with self.subTest(question=question), self.assertRaises(ValueError):
                calculate(question)
