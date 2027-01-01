import unittest
from unittest.mock import patch

from pydantic import ValidationError

from main import ChatRequest, FeedbackRequest, chat, feedback


class ChatApiTests(unittest.TestCase):
    def test_chat_passes_language_and_returns_sources(self):
        expected = {
            "answer": "Réponse sourcée.",
            "sources": [{
                "title": "Notice officielle",
                "source_name": "BDPM",
                "url": "https://example.test/notice",
                "section": "4.1",
                "section_title": "Indications",
                "source_type": "medication_rcp",
                "clinical_validation": "official_rcp",
            }],
            "language": "fr",
        }
        with patch("main.generate_chat_response", return_value=expected) as generate:
            response = chat(ChatRequest(
                question="À quoi sert ce médicament ?",
                language="fr",
            ))

        generate.assert_called_once_with("À quoi sert ce médicament ?", "fr")
        self.assertEqual(response["sources"], expected["sources"])
        self.assertEqual(response["answer"], expected["answer"])

    def test_chat_rejects_questions_over_the_limit(self):
        with self.assertRaises(ValidationError):
            ChatRequest(question="x" * 2001)

    def test_feedback_does_not_require_or_store_the_question(self):
        with patch("main.logger.info") as log:
            response = feedback(FeedbackRequest(rating="useful"))

        self.assertEqual(response, {"status": "received"})
        self.assertEqual(log.call_args.args[1], "useful")


if __name__ == "__main__":
    unittest.main()
