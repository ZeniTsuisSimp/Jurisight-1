import io
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from endee.exceptions import NotFoundException
from qdrant_client import QdrantClient

from backend import api
from backend.retrieval import DocumentIndex, _QDRANT_CLIENTS


class _FakeEmbeddingModel:
    def encode(self, texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False):
        vectors = []
        for idx, text in enumerate(texts):
            vec = np.zeros(4, dtype=np.float32)
            lower = text.lower()
            vec[0] = 1.0 if "terminate" in lower or "termination" in lower else 0.1
            vec[1] = 1.0 if "payment" in lower or "fee" in lower else 0.1
            vec[2] = 1.0 if "indemnify" in lower else 0.1
            vec[3] = 0.2 + 0.05 * idx
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            vectors.append(vec)
        return np.array(vectors, dtype=np.float32)


class EndeeRetrievalTests(unittest.TestCase):
    def setUp(self):
        _QDRANT_CLIENTS.clear()

    @patch("backend.retrieval._get_embedding_model", return_value=_FakeEmbeddingModel())
    @patch("backend.retrieval.check_endee_status", return_value={"connected": True, "index_count": 0})
    @patch("backend.retrieval._create_endee_client")
    def test_build_and_search_uses_endee(self, mock_client_factory, _mock_status, _mock_model):
        mock_client = MagicMock()
        mock_index = MagicMock()
        mock_client.get_index.side_effect = [NotFoundException("missing"), mock_index]
        mock_index.query.return_value = [
            {
                "id": "doc123_0",
                "similarity": 0.94,
                "meta": {
                    "doc_id": "doc123",
                    "chunk_index": 0,
                    "text": "Either party may terminate with 30 days notice.",
                },
            }
        ]
        mock_client_factory.return_value = mock_client

        with patch.dict(os.environ, {"USE_EMBEDDINGS": "true"}, clear=False):
            idx = DocumentIndex(doc_id="doc123", doc_name="contract.pdf")
            idx.build([
                "Either party may terminate with 30 days notice.",
                "Payment terms are net 30 days.",
            ])
            results = idx.search_with_scores("How to terminate?", k=2)

        self.assertEqual(idx.backend, "endee")
        self.assertIsNone(idx.endee_error)
        mock_client.create_index.assert_called_once()
        mock_index.upsert.assert_called_once()
        mock_index.query.assert_called_once()
        query_kwargs = mock_index.query.call_args.kwargs
        self.assertEqual(query_kwargs["filter"], [{"doc_id": {"$eq": "doc123"}}])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["backend"], "endee")
        self.assertAlmostEqual(results[0]["score"], 0.94)
        self.assertIn("terminate", results[0]["text"])

    @patch("backend.retrieval._get_embedding_model", return_value=_FakeEmbeddingModel())
    @patch("backend.retrieval.check_endee_status", return_value={"connected": False, "error": "Endee down"})
    def test_falls_back_to_qdrant_when_endee_unavailable(self, _mock_status, _mock_model):
        with patch.dict(os.environ, {"USE_EMBEDDINGS": "true"}, clear=False):
            idx1 = DocumentIndex(doc_id="doc_q1", doc_name="contract1.pdf")
            idx1.build([
                "Payment terms are net 30 days.",
                "Either party may terminate with 30 days notice.",
            ])
            idx2 = DocumentIndex(doc_id="doc_q2", doc_name="contract2.pdf")
            idx2.build(["Vendor shall indemnify Client completely."])

            results = idx1.search_with_scores("termination notice", k=1)

        self.assertEqual(idx1.backend, "qdrant")
        self.assertIn("Endee down", idx1.endee_error)
        self.assertEqual(results[0]["backend"], "qdrant")
        self.assertIn("terminate", results[0]["text"])
        self.assertNotIn("indemnify", results[0]["text"])

    @patch("backend.retrieval._get_embedding_model", return_value=_FakeEmbeddingModel())
    @patch("backend.retrieval._get_qdrant_client", side_effect=RuntimeError("Qdrant down"))
    @patch("backend.retrieval.check_endee_status", return_value={"connected": False, "error": "Endee down"})
    def test_falls_back_to_numpy_when_endee_and_qdrant_unavailable(
        self, _mock_status, _mock_qdrant, _mock_model
    ):
        with patch.dict(os.environ, {"USE_EMBEDDINGS": "true"}, clear=False):
            idx = DocumentIndex(doc_id="doc456", doc_name="contract.pdf")
            idx.build([
                "Payment terms are net 30 days.",
                "Either party may terminate with 30 days notice.",
            ])
            results = idx.search_with_scores("termination notice", k=1)

        self.assertEqual(idx.backend, "numpy_cosine")
        self.assertIn("Endee down", idx.endee_error)
        self.assertIn("Qdrant down", idx.qdrant_error)
        self.assertEqual(results[0]["backend"], "numpy_cosine")
        self.assertIn("terminate", results[0]["text"])

    def test_keyword_mode_when_embeddings_disabled(self):
        with patch.dict(os.environ, {"USE_EMBEDDINGS": "false"}, clear=False):
            idx = DocumentIndex(doc_id="doc789")
            idx.build(["Alpha beta.", "Penalty applies for late payment."])
            results = idx.search_with_scores("late penalty", k=1)

        self.assertEqual(idx.backend, "keyword")
        self.assertEqual(results[0]["backend"], "keyword")
        self.assertIn("Penalty", results[0]["text"])


class ApiRagWorkflowTests(unittest.TestCase):
    def setUp(self):
        api.DOCS.clear()
        self.client = api.app.test_client()

    @patch("backend.api.check_qdrant_status", return_value={"connected": True, "mode": "memory"})
    @patch("backend.api.check_endee_status", return_value={"connected": False, "error": "offline"})
    def test_health_reports_qdrant_when_endee_unavailable(self, _mock_endee, _mock_qdrant):
        with patch.dict(
            os.environ,
            {"AI_PROVIDER": "groq", "GROQ_API_KEY": "test-key"},
            clear=False,
        ):
            resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["active_vector_db"], "qdrant")
        self.assertFalse(data["endee"]["connected"])
        self.assertTrue(data["qdrant"]["connected"])
        self.assertEqual(data["ai_provider"], "groq")
        self.assertEqual(data["ai_model"], "openai/gpt-oss-20b")
        self.assertTrue(data["ai_configured"])

    @patch("backend.api.review_clauses_with_ai", return_value="Clause check OK.")
    @patch("backend.api.answer_question", return_value="Grounded RAG answer citing Excerpt 1.")
    @patch("backend.api.summarize_from_index", return_value="Executive summary highlighting Termination and Penalty.")
    @patch("backend.retrieval._get_embedding_model", return_value=_FakeEmbeddingModel())
    @patch("backend.retrieval.check_endee_status", return_value={"connected": True, "index_count": 1})
    @patch("backend.retrieval._create_endee_client")
    @patch(
        "backend.api.extract_text",
        return_value="Payment terms are net 30. Either party may terminate on 30 days notice. Late payment incurs a penalty.",
    )
    def test_upload_summary_clauses_and_rag_chat(
        self,
        _mock_extract,
        mock_client_factory,
        _mock_status,
        _mock_model,
        mock_summarize,
        mock_answer,
        mock_review,
    ):
        mock_client = MagicMock()
        mock_index = MagicMock()
        mock_client.get_index.return_value = mock_index
        mock_index.query.return_value = [
            {
                "id": "chunk_0",
                "similarity": 0.91,
                "meta": {
                    "doc_id": "any",
                    "chunk_index": 0,
                    "text": "Either party may terminate on 30 days notice.",
                },
            }
        ]
        mock_client_factory.return_value = mock_client

        with tempfile.TemporaryDirectory() as cache_dir:
            with patch.dict(
                os.environ,
                {"USE_EMBEDDINGS": "true", "DOC_CACHE_DIR": cache_dir},
                clear=False,
            ):
                upload_resp = self.client.post(
                    "/api/documents",
                    data={
                        "file": (io.BytesIO(b"fake pdf bytes"), "agreement.pdf"),
                        "extra_rules": '["Flag hidden fees"]',
                    },
                    content_type="multipart/form-data",
                )

                self.assertEqual(upload_resp.status_code, 200)
                upload_data = upload_resp.get_json()
                self.assertIn("Termination", upload_data["key_points"])
                self.assertIn("Penalty", upload_data["key_points"])
                self.assertEqual(upload_data["retrieval_backend"], "endee")
                self.assertEqual(upload_data["extra_rules"], ["Flag hidden fees"])
                self.assertGreaterEqual(upload_data["risk_summary"]["High"], 1)
                self.assertIsNotNone(mock_summarize.call_args.kwargs.get("clauses"))
                self.assertEqual(mock_summarize.call_args.kwargs.get("extra_rules"), ["Flag hidden fees"])

                review_resp = self.client.post(
                    f"/api/documents/{upload_data['document_id']}/clauses/review",
                    json={"extra_rules": ["Check auto-renewal"]},
                )
                self.assertEqual(review_resp.status_code, 200)
                self.assertEqual(review_resp.get_json()["review"], "Clause check OK.")
                self.assertEqual(mock_review.call_args.kwargs.get("extra_rules"), ["Check auto-renewal"])

                # Simulate backend restart by clearing in-memory DOCS
                api.DOCS.clear()

                chat_resp = self.client.post(
                    "/api/chat",
                    json={
                        "document_id": upload_data["document_id"],
                        "question": "How can I terminate?",
                        "history": [{"role": "user", "content": "Hi"}],
                        "top_k": 3,
                    },
                )
        self.assertEqual(chat_resp.status_code, 200)
        chat_data = chat_resp.get_json()
        self.assertEqual(chat_data["answer"], "Grounded RAG answer citing Excerpt 1.")
        self.assertEqual(chat_data["retrieval_backend"], "endee")
        self.assertEqual(chat_data["sources"][0]["score"], 0.91)
        self.assertEqual(mock_answer.call_args.kwargs.get("extra_rules"), ["Check auto-renewal"])


if __name__ == "__main__":
    unittest.main()
