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


class ExactArithmeticTests(TestCase):
    """Typed decimals are exact fractions, so binary rounding never shows in an answer."""

    def test_decimal_remainders_and_cancellations_are_exact(self) -> None:
        # Binary floats give 0.1, 2.78e-17 and 5.55e-17 for these.
        for question, answer in (("0.3 % 0.1", "0.3 % 0.1 = 0"), ("1.1 % 0.1", "1.1 % 0.1 = 0"),
                                 ("0.1 * 3 - 0.3", "0.1 * 3 - 0.3 = 0"), ("1/3*3", "1/3*3 = 1"),
                                 ("2 ** -2", "2 ** -2 = 0.25"), ("10 / 3", "10 / 3 = 3.33333333333")):
            with self.subTest(question=question):
                self.assertEqual(calculate(question), answer)

    def test_precedence_associativity_and_sign_follow_standard_rules(self) -> None:
        for question, answer in (("2 ** 3 ** 2", "2 ** 3 ** 2 = 512"),      # right-associative
                                 ("-2 ** 2", "-2 ** 2 = -4"),               # power binds tighter than minus
                                 ("(-2) ** 2", "(-2) ** 2 = 4"),
                                 ("10 % -3", "10 % -3 = -2"),               # remainder takes the divisor's sign
                                 ("2 + 3 * 4", "2 + 3 * 4 = 14")):
            with self.subTest(question=question):
                self.assertEqual(calculate(question), answer)

    def test_thousands_separators_are_read_but_lists_and_decimal_commas_are_not(self) -> None:
        self.assertEqual(calculate("1,000 * 3"), "1000 * 3 = 3000")
        self.assertEqual(calculate("1,234.5 + 0.5"), "1234.5 + 0.5 = 1235")
        self.assertEqual(calculate("15% of 1,200"), "15% of 1200 = 180")
        self.assertEqual(calculate("mean of 1,2,3"), "mean of 1,2,3 = 2")  # a list, not 123
        self.assertIsNone(calculate("1,5 + 2"))                            # ambiguous decimal comma

    def test_values_that_are_small_but_huge_to_represent_are_refused(self) -> None:
        self.assertTrue(calculate("((1/3)**12)**12").startswith("((1/3)**12)**12 = 1.97033159e-69"))
        for question in ("((((1/7)**12)**12)**12)**12", "9**9**9", "0**-1", "2**0.5", "7 / 0", "5 % 0"):
            with self.subTest(question=question), self.assertRaises(ValueError):
                calculate(question)
