import os
import unittest
from unittest.mock import patch

from backend.analysis import (
    AIRateLimitError,
    GeminiRateLimitError,
    call_ai,
    call_gemini,
    detect_clauses,
    review_clauses_with_ai,
    summarize_from_index,
)
from backend.chat import answer_question


class CallAIProviderTests(unittest.TestCase):
    def setUp(self):
        self.env = {
            "AI_PROVIDER": "gemini",
            "GEMINI_API_KEY": "test-key",
            "GEMINI_MODEL": "test-model",
        }

    @patch("backend.analysis.requests.post")
    def test_call_ai_uses_groq_chat_completions_by_default(self, post):
        response = unittest.mock.Mock()
        response.status_code = 200
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "choices": [{"message": {"content": "Groq answer"}}]
        }
        post.return_value = response
        env = {
            "AI_PROVIDER": "groq",
            "GROQ_API_KEY": "test-key",
            "GROQ_MODEL": "test-model",
        }

        with patch.dict(os.environ, env, clear=False):
            result = call_ai([{"role": "user", "content": "test"}], max_tokens=123)

        self.assertEqual(result, "Groq answer")
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(kwargs["json"]["model"], "test-model")
        self.assertEqual(kwargs["json"]["max_completion_tokens"], 123)

    @patch("backend.analysis.requests.post")
    def test_groq_default_model_uses_low_reasoning_effort(self, post):
        response = unittest.mock.Mock()
        response.status_code = 200
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "choices": [{"message": {"content": "OK"}}]
        }
        post.return_value = response

        with patch.dict(
            os.environ,
            {"AI_PROVIDER": "groq", "GROQ_API_KEY": "test-key"},
            clear=True,
        ):
            result = call_ai([{"role": "user", "content": "test"}])

        self.assertEqual(result, "OK")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "openai/gpt-oss-20b")
        self.assertEqual(payload["reasoning_effort"], "low")

    @patch("backend.analysis.time.sleep")
    @patch("backend.analysis.requests.post")
    def test_groq_rate_limit_raises_provider_neutral_error(self, post, sleep):
        limited = unittest.mock.Mock()
        limited.status_code = 429
        limited.headers = {"Retry-After": "0"}
        post.return_value = limited
        env = {"AI_PROVIDER": "groq", "GROQ_API_KEY": "test-key"}

        with patch.dict(os.environ, env, clear=False):
            with self.assertRaises(AIRateLimitError):
                call_ai([{"role": "user", "content": "test"}])

        self.assertEqual(post.call_count, 4)
        self.assertEqual(sleep.call_count, 3)

    @patch("backend.analysis.time.sleep")
    @patch("backend.analysis.requests.post")
    def test_retries_rate_limit_then_succeeds(self, post, sleep):
        with patch.dict(os.environ, self.env, clear=False):
            limited = unittest.mock.Mock()
            limited.status_code = 429
            limited.headers = {"Retry-After": "0"}

            success = unittest.mock.Mock()
            success.status_code = 200
            success.raise_for_status.return_value = None
            success.json.return_value = {
                "candidates": [{
                    "content": {"parts": [{"text": "summary"}]}
                }]
            }

            post.side_effect = [limited, success]

            result = call_gemini([{"role": "user", "content": "test"}])

        self.assertEqual(result, "summary")
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(0)

    @patch("backend.analysis.time.sleep")
    @patch("backend.analysis.requests.post")
    def test_raises_rate_limit_error_after_retries(self, post, sleep):
        limited = unittest.mock.Mock()
        limited.status_code = 429
        limited.headers = {}
        post.return_value = limited

        with patch.dict(os.environ, self.env, clear=False):
            with self.assertRaises(GeminiRateLimitError):
                call_gemini([{"role": "user", "content": "test"}])

        self.assertEqual(post.call_count, 4)


class VectorSummaryTests(unittest.TestCase):
    @patch("backend.analysis._bart_summarize_texts", return_value=["Client pays $5,000 monthly; either side can cancel with 30 days notice."])
    @patch("backend.analysis.call_ai")
    def test_summarize_from_index_uses_bart_by_default(self, mock_gemini, mock_bart):
        class TestIndex:
            chunks = ["Service Agreement between Alpha Corp and Beta LLC."]

            def search(self, query, k=4):
                return self.chunks

            def search_with_scores(self, query, k=1):
                return [{"text": self.chunks[0], "score": 0.88, "chunk_index": 0, "backend": "qdrant"}]

        clauses = [
            {
                "name": "Termination",
                "risk": "Medium",
                "text": "Either party may terminate with 30 days notice.",
                "explanation": "Review exit conditions and notice requirements.",
            }
        ]
        with patch.dict(os.environ, {"USE_BART": "true"}, clear=False):
            result = summarize_from_index(
                TestIndex(),
                clauses=clauses,
                extra_rules=["Check 30-day termination notice"],
            )

        mock_bart.assert_called_once()
        mock_gemini.assert_not_called()
        self.assertIn("Quick Summary in Easy Words (BART AI)", result)
        self.assertIn("Termination", result)
        self.assertIn("Check 30-day termination notice", result)

    @patch("backend.analysis.call_ai", return_value="executive summary")
    def test_summarize_from_index_makes_one_ai_call(self, call_ai):
        class TestIndex:
            def search(self, query, k=4):
                return ["Representative legal passage."]

        with patch.dict(os.environ, {"USE_BART": "false"}, clear=False):
            result = summarize_from_index(TestIndex())

        self.assertEqual(result, "executive summary")
        call_ai.assert_called_once()

    @patch("backend.analysis.call_ai", return_value="summary with clauses")
    def test_summarize_from_index_includes_major_clauses_in_prompt(self, call_gemini):
        class TestIndex:
            def search(self, query, k=4):
                return ["Either party may terminate with 30 days notice."]

        clauses = [
            {
                "name": "Termination",
                "risk": "Medium",
                "text": "Either party may terminate with 30 days notice.",
                "explanation": "Review exit conditions and notice requirements.",
            },
            {
                "name": "Penalty",
                "risk": "High",
                "text": "Late payment incurs a 5% late fee.",
                "explanation": "Review monetary consequences and when they apply.",
            },
        ]

        with patch.dict(os.environ, {"USE_BART": "false"}, clear=False):
            result = summarize_from_index(
                TestIndex(),
                clauses=clauses,
                extra_rules=["Check if there is a 30-day exit option"],
            )

        self.assertEqual(result, "summary with clauses")
        prompt_sent = call_gemini.call_args[0][0][1]["content"]
        self.assertIn("Termination", prompt_sent)
        self.assertIn("Penalty", prompt_sent)
        self.assertIn("High", prompt_sent)
        self.assertIn("Major Clauses & Risk Highlights", prompt_sent)
        self.assertIn("Quick Summary in Easy Words", prompt_sent)
        self.assertIn("Check if there is a 30-day exit option", prompt_sent)

    @patch("backend.analysis.call_ai", return_value="ai clause review")
    def test_review_clauses_with_ai_forwards_clauses_and_rules(self, call_gemini):
        class TestIndex:
            def search(self, query, k=3):
                return ["Vendor indemnity is uncapped."]

        clauses = [{"name": "Indemnity", "risk": "High", "text": "Vendor indemnity is uncapped.", "explanation": "Review indemnity"}]
        result = review_clauses_with_ai(
            TestIndex(),
            clauses,
            extra_rules=["Flag uncapped liability"],
            doc_name="service.pdf",
        )

        self.assertEqual(result, "ai clause review")
        prompt_sent = call_gemini.call_args[0][0][1]["content"]
        self.assertIn("Flag uncapped liability", prompt_sent)
        self.assertIn("Indemnity", prompt_sent)

    @patch("backend.chat.call_ai", return_value="Easy-words RAG answer.")
    def test_answer_question_uses_easy_words_and_extra_rules(self, call_gemini):
        result = answer_question(
            "What is the penalty?",
            [{"text": "Late fee is 5%.", "chunk_index": 0, "score": 0.9}],
            "lease.pdf",
            extra_rules=["Always highlight late fees"],
        )

        self.assertEqual(result, "Easy-words RAG answer.")
        system_prompt = call_gemini.call_args[0][0][0]["content"]
        user_prompt = call_gemini.call_args[0][0][1]["content"]
        self.assertIn("easy, simple, everyday English", system_prompt)
        self.assertIn("Always highlight late fees", user_prompt)


class ClauseDetectionTests(unittest.TestCase):
    def test_detects_core_and_extended_clauses(self):
        text = (
            "Payment terms require net 30 invoice settlement. "
            "Either party may terminate with 30 days notice. "
            "Vendor shall indemnify Client against third-party claims. "
            "Any dispute resolution shall proceed by binding arbitration."
        )
        clauses = detect_clauses(text)
        names = {c["name"] for c in clauses}
        self.assertIn("Payment & Fees", names)
        self.assertIn("Termination", names)
        self.assertIn("Indemnity", names)
        self.assertIn("Dispute Resolution", names)

        indemnity = next(c for c in clauses if c["name"] == "Indemnity")
        self.assertEqual(indemnity["risk"], "High")


if __name__ == "__main__":
    unittest.main()
