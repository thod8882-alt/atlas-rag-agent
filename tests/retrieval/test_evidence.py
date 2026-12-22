import unittest

from rag_agent.retrieval.evidence import answers_field, contains_secret


class SecretFilterTests(unittest.TestCase):
    def test_credential_shapes_are_caught(self):
        for text in (
            "api key: sk-live-0123456789abcdefghij",           # records render api_key as "api key"
            '{"password": "hunter22"}',
            '"api_key": "abc123"',
            "token = 9f8e7d6c5b4a39281706f5e4d3c2b1a0",
            "passcode: 4471",
            "passwd=letmein",
            "ghp_" + "a1B2" * 9,
            "github_pat_" + "x" * 30,
            "use sk-proj-ABCDEFGHIJKLMNOPQRSTUV to call it",
            "sk-ant-api03-abcdefghijkl",
        ):
            with self.subTest(text=text):
                self.assertTrue(contains_secret(text))

    def test_ordinary_library_text_is_not_a_secret(self):
        for text in (
            "password reset steps: open Settings, then Account.",
            "BM25 k1: 1.2",
            "Token: a unit of text the model reads, often part of a word.",
            "Chunk size is 1000 characters with 200 tokens of overlap.",
            "The sk- prefix marks some API keys.",
        ):
            with self.subTest(text=text):
                self.assertFalse(contains_secret(text))



class AttributeCoverageTests(unittest.TestCase):
    """The entity can be in the library while the asked attribute is not: then nothing is quotable."""

    def test_description_without_the_asked_attribute_is_rejected(self):
        for question, description in (
            ("What is the population of Lagos?", "Lagos — largest city in Nigeria."),
            ("How tall is the Burj Khalifa?", "Burj Khalifa — skyscraper in Dubai."),
            ("When was the Sydney Opera House built?", "Sydney Opera House — performing arts centre in Sydney."),
            ("Who painted The Night Watch?", "The Night Watch — painting in the Rijksmuseum."),
            ("What is the capital of Peru?", "Peru — country in South America."),
            ("What currency does Chile use?", "Chile — country in South America."),
            ("What is the default value of MAX_UPLOADS?", "Set MAX_UPLOADS in .env."),
            ("How do I raise the 20-file upload limit?", "Each chat accepts at most 20 files."),
            ("How long does the installer take to run?", "The installer downloads about 586 MB."),
            ("Dân số của Lagos là bao nhiêu?", "Lagos — thành phố lớn nhất Nigeria."),
            ("Tháp Burj Khalifa cao bao nhiêu mét?", "Burj Khalifa — tòa nhà chọc trời ở Dubai."),
            ("Ai đã vẽ bức tranh Đêm tuần tra?", "Đêm tuần tra — bức tranh ở Rijksmuseum."),
            ("Làm sao để tăng giới hạn 20 tệp?", "Mỗi cuộc trò chuyện nhận tối đa 20 tệp."),
        ):
            with self.subTest(question=question):
                self.assertFalse(answers_field(question, description))

    def test_evidence_that_states_the_attribute_is_accepted(self):
        for question, evidence in (
            ("What is the population of Lagos?", "Lagos has about 15 million inhabitants."),
            ("How tall is the Burj Khalifa?", "Burj Khalifa — skyscraper in Dubai, 828 metres tall."),
            ("When was the Sydney Opera House built?", "The Sydney Opera House opened in 1973."),
            ("Who painted The Night Watch?", "The Night Watch — painting by Rembrandt."),
            ("What is the capital of Peru?", "Lima — capital and largest city of Peru."),
            ("How many players does a game of chess have?", "Chess is a game for two players."),
            ("What is the default value of MAX_UPLOADS?", "MAX_UPLOADS defaults to 20."),
            ("How do I raise the 20-file upload limit?", "Set MAX_UPLOADS=50 in .env and restart."),
            ("How long does the installer take to run?", "The installer finishes in about 5 minutes."),
            ("Which languages can I ask questions in?", "You can ask questions in English or Vietnamese."),
            ("Ai đã tạo ra ngôn ngữ Python?", "Python — ngôn ngữ lập trình do Guido van Rossum tạo ra."),
            ("Đỉnh Everest cao bao nhiêu mét?", "Everest — ngọn núi cao nhất, với độ cao 8,848 mét."),
        ):
            with self.subTest(question=question):
                self.assertTrue(answers_field(question, evidence))

    def test_questions_without_an_attribute_cue_are_unaffected(self):
        # Paraphrased training questions: "tăng độ phủ" (raise coverage) is not a limit or setting.
        for question, evidence in (
            ("Làm sao viết lại câu truy vấn ngắn thành nhiều biến thể để tăng độ phủ?",
             "Query expansion: adding related words to a search query."),
            ("How do I change the search method?", "Open My files, expand Search settings and pick a method."),
            ("When does finetune.py install the new model?", "finetune.py installs the model only if it wins."),
            ("How long can a question be?", "The question box accepts up to 2,000 characters."),
        ):
            with self.subTest(question=question):
                self.assertTrue(answers_field(question, evidence))


if __name__ == "__main__":
    unittest.main()
