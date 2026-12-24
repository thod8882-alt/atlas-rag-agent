"""Synthetic grounding checks, separate from evaluation documents and questions."""
import unittest

from rag_agent.retrieval.evidence import Passage, answers_field, verify_quote


class QuantityEvidenceTests(unittest.TestCase):
    def test_count_is_not_a_measurement_or_identifier(self):
        for question, text in (
            ("How many parcels fit?", "Each parcel weighs 2.5 kg."),
            ("How many parcels fit?", "Each parcel can weigh ten kilograms."),
            ("How many parcels fit?", "Each parcel costs $10."),
            ("How many bags can I check?", "Check-in for bags closes at 15:30."),
            ("How many seats are in C203?", "C203 has reserved seating."),
            ("How many tickets can I reserve?", "Tickets are free."),
            ("What is the number of entries?", "Each entry has a 1,200-character limit."),
            ("Có bao nhiêu ghế?", "Giảm giá ghế 25%."),
            ("Mỗi buổi có bao nhiêu người?", "Mỗi buổi kéo dài 90 phút."),
            ("How many attachments can I send?", "The maximum attachment size is 8–16MiB."),
            ("How many boats arrive per day?", "Each journey lasts twenty five minutes."),
            ("Công ty có bao nhiêu nhân viên?", "Công ty có nhiều nhân viên."),
            ("Trạm có bao nhiêu xe?", "Trạm mở cửa từ 07:00."),
        ):
            with self.subTest(question=question, text=text):
                self.assertFalse(answers_field(question, text))

    def test_explicit_measure_requires_compatible_evidence(self):
        for question, text in (
            ("How many MB are allowed?", "You may upload 3 images."),
            ("How many words per report?", "Reports are limited to 12 pages."),
            ("How many minutes per session?", "Each session has 15 participants."),
            ("How many PDF pages can I upload?", "You may upload 3 documents."),
            ("Túi nặng bao nhiêu kg?", "Một bộ gồm 6 túi."),
        ):
            with self.subTest(question=question, text=text):
                self.assertFalse(answers_field(question, text))

    def test_real_counts_and_measurements_survive(self):
        for question, text in (
            ("How many parcels fit?", "Four parcels of 2 kg each fit."),
            ("How many seats are in C203?", "C203 has 12 seats."),
            ("How many attachments can I send?", "The maximum is 6."),
            ("How many messages per day?", "Unlimited messages per day."),
            ("How many words per report?", "Each report can contain 2,500 words."),
            ("How many megabytes can I send?", "Send up to 2GB per day."),
            ("How many vacation days are allowed?", "Employees receive 20 days of leave."),
            ("How many paid vacation days can I take?", "Employees receive 15 paid days."),
            ("How many PDF pages can I upload?", "The upload limit is 40 pages."),
            ("How many words are allowed?", "The word limit is 300. Please submit online."),
            ("How many reports per day?", "Submit two reports each day."),
            ("How many minutes per session?", "Mỗi buổi kéo dài 2 giờ."),
            ("Mỗi buổi có bao nhiêu người?", "Mỗi buổi kéo dài 90 phút cho 20 người."),
            ("Túi nặng bao nhiêu kg?", "The bag weighs 500 grams."),
            ("Giá vé là bao nhiêu?", "Vé miễn phí."),
            ("How much does it cost?", "Admission is free."),
            ("Which room has reserved seating?", "C203 has reserved seating."),
        ):
            with self.subTest(question=question, text=text):
                self.assertTrue(answers_field(question, text))

    def test_a_count_elsewhere_in_the_passage_cannot_validate_a_wrong_quote(self):
        question = "How many pictures can I submit?"
        wrong = "A picture has a size limit of 12 MB."
        right = "You may submit two pictures."
        source = Passage("rules.md", f"{wrong} {right}")
        self.assertTrue(answers_field(question, source.text))
        self.assertIsNone(verify_quote(question, [source], 0, wrong))
        self.assertEqual(verify_quote(question, [source], 0, right), Passage(source.source, right))
