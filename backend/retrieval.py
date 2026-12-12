import os
import re
import threading
import uuid
import numpy as np

_MODEL_LOCK = threading.Lock()
_EMBEDDING_MODELS = {}
_QDRANT_LOCK = threading.Lock()
_QDRANT_CLIENTS = {}

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_ENDEE_INDEX = "jurisight_documents"
DEFAULT_QDRANT_COLLECTION = "jurisight_documents"
MAX_ENDEE_BATCH_SIZE = 500
MAX_QDRANT_BATCH_SIZE = 500


def _sanitize_index_name(name: str, dimension: int) -> str:
    """Build a valid Endee/Qdrant collection name (alphanumeric + underscores, <= 48 chars)."""
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", name or DEFAULT_ENDEE_INDEX).strip("_")
    if not clean:
        clean = DEFAULT_ENDEE_INDEX
    suffix = f"_{dimension}"
    max_prefix_len = 48 - len(suffix)
    return f"{clean[:max_prefix_len]}{suffix}"


def _get_embedding_model(model_name: str):
    """Load and cache the SentenceTransformer model per process."""
    with _MODEL_LOCK:
        if model_name not in _EMBEDDING_MODELS:
            from sentence_transformers import SentenceTransformer

            print(f"[Jurisight] Loading embedding model: {model_name}...")
            try:
                _EMBEDDING_MODELS[model_name] = SentenceTransformer(
                    model_name, local_files_only=True
                )
            except Exception:
                _EMBEDDING_MODELS[model_name] = SentenceTransformer(model_name)
        return _EMBEDDING_MODELS[model_name]


def _create_endee_client():
    """Instantiate an Endee client from environment variables."""
    from endee import Endee

    token = (os.getenv("ENDEE_TOKEN") or "").strip() or None
    base_url = (os.getenv("ENDEE_BASE_URL") or "").strip()

    client = Endee(token=token)
    if base_url:
        client.set_base_url(base_url.rstrip("/"))
    return client


def _get_qdrant_client():
    """Return a shared QdrantClient (remote URL, local path, or embedded in-memory)."""
    from qdrant_client import QdrantClient

    url = (os.getenv("QDRANT_URL") or "").strip()
    api_key = (os.getenv("QDRANT_API_KEY") or "").strip() or None
    local_path = (os.getenv("QDRANT_PATH") or "").strip()

    if url:
        cache_key = f"url:{url}"
    elif local_path:
        cache_key = f"path:{local_path}"
    else:
        cache_key = "memory"

    with _QDRANT_LOCK:
        if cache_key not in _QDRANT_CLIENTS:
            if url:
                _QDRANT_CLIENTS[cache_key] = QdrantClient(url=url, api_key=api_key, timeout=5)
            elif local_path:
                _QDRANT_CLIENTS[cache_key] = QdrantClient(path=local_path)
            else:
                _QDRANT_CLIENTS[cache_key] = QdrantClient(":memory:")
        return _QDRANT_CLIENTS[cache_key]


def check_endee_status() -> dict:
    """Check connectivity and index status for the configured Endee server."""
    import requests

    client = _create_endee_client()
    try:
        resp = requests.get(
            f"{client.base_url}/index/list",
            headers={"Authorization": f"{client.token}"},
            timeout=1.5,
        )
        resp.raise_for_status()
        indexes = resp.json()
        index_names = [
            idx.get("name") if isinstance(idx, dict) else str(idx)
            for idx in (indexes or [])
        ]
        return {
            "connected": True,
            "base_url": client.base_url,
            "index_count": len(index_names),
            "indexes": index_names,
        }
    except Exception as exc:
        return {
            "connected": False,
            "base_url": client.base_url,
            "error": str(exc),
        }


def check_qdrant_status() -> dict:
    """Check status of the Qdrant fallback vector database."""
    url = (os.getenv("QDRANT_URL") or "").strip()
    local_path = (os.getenv("QDRANT_PATH") or "").strip()
    mode = "url" if url else ("local_path" if local_path else "memory")
    try:
        client = _get_qdrant_client()
        collections = [c.name for c in client.get_collections().collections]
        return {
            "connected": True,
            "mode": mode,
            "location": url or local_path or ":memory:",
            "collection_count": len(collections),
            "collections": collections,
        }
    except Exception as exc:
        return {
            "connected": False,
            "mode": mode,
            "location": url or local_path or ":memory:",
            "error": str(exc),
        }


class DocumentIndex:
    """Vector index backed by SentenceTransformers + Endee (primary) with Qdrant fallback."""

    def __init__(self, doc_id: str | None = None, doc_name: str = "document"):
        self.doc_id = doc_id or uuid.uuid4().hex
        self.doc_name = doc_name
        self.chunks = []
        self.model = None
        self.vectors = None
        self.backend = "keyword"
        self.endee_index_name = None
        self.endee_error = None
        self.qdrant_collection_name = None
        self.qdrant_error = None
        self._endee_client = None
        self._endee_index = None
        self._qdrant_client = None

    def build(self, chunks):
        self.chunks = list(chunks or [])
        self.vectors = None
        self._endee_index = None
        self._qdrant_client = None
        self.endee_error = None
        self.qdrant_error = None

        if not self.chunks:
            return

        if os.getenv("USE_EMBEDDINGS", "true").lower() in ("false", "0", "no"):
            print(f"[Jurisight] Fast keyword indexing completed: {len(self.chunks)} chunks")
            self.backend = "keyword"
            return

        model_name = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        try:
            self.model = _get_embedding_model(model_name)
            print(f"[Jurisight] Generating embeddings for {len(self.chunks)} chunks...")
            self.vectors = self.model.encode(
                self.chunks,
                normalize_embeddings=True,
                batch_size=32,
                show_progress_bar=False,
            )
            self.backend = "numpy_cosine"
        except Exception as exc:
            print("[Jurisight] Embedding model unavailable; using keyword search:", exc)
            self.model = None
            self.vectors = None
            self.backend = "keyword"
            return

        if not self._upsert_to_endee():
            self._upsert_to_qdrant()

    def _get_or_create_endee_index(self, client, index_name: str, dimension: int):
        from endee import Precision
        from endee.exceptions import ConflictException, NotFoundException

        precision_name = os.getenv("ENDEE_PRECISION", "float32").lower()
        precision_map = {
            "binary": Precision.BINARY2,
            "float16": Precision.FLOAT16,
            "float32": Precision.FLOAT32,
            "int16": Precision.INT16,
            "int8": Precision.INT8,
        }
        precision = precision_map.get(precision_name, Precision.FLOAT32)

        try:
            return client.get_index(name=index_name)
        except NotFoundException:
            try:
                client.create_index(
                    name=index_name,
                    dimension=dimension,
                    space_type="cosine",
                    precision=precision,
                )
            except ConflictException:
                pass
            return client.get_index(name=index_name)

    def _upsert_to_endee(self) -> bool:
        if self.vectors is None or len(self.vectors) == 0:
            return False

        dimension = int(self.vectors.shape[1])
        base_name = os.getenv("ENDEE_INDEX_NAME", DEFAULT_ENDEE_INDEX)
        self.endee_index_name = _sanitize_index_name(base_name, dimension)

        try:
            status = check_endee_status()
            if not status.get("connected"):
                raise ConnectionError(status.get("error") or "Endee server unreachable")

            self._endee_client = _create_endee_client()
            self._endee_index = self._get_or_create_endee_index(
                self._endee_client,
                self.endee_index_name,
                dimension,
            )

            records = [
                {
                    "id": f"{self.doc_id}_{idx}",
                    "vector": self.vectors[idx].tolist(),
                    "meta": {
                        "doc_id": self.doc_id,
                        "doc_name": self.doc_name,
                        "chunk_index": idx,
                        "text": chunk,
                    },
                    "filter": {
                        "doc_id": self.doc_id,
                    },
                }
                for idx, chunk in enumerate(self.chunks)
            ]

            for start in range(0, len(records), MAX_ENDEE_BATCH_SIZE):
                self._endee_index.upsert(records[start : start + MAX_ENDEE_BATCH_SIZE])

            self.backend = "endee"
            self.endee_error = None
            print(
                f"[Jurisight] Indexed {len(records)} chunks into Endee "
                f"index '{self.endee_index_name}'."
            )
            return True
        except Exception as exc:
            self.endee_error = str(exc)
            self._endee_index = None
            print(
                f"[Jurisight] Endee unavailable ({exc}); "
                "switching to Qdrant vector database fallback."
            )
            return False

    def _upsert_to_qdrant(self) -> bool:
        if self.vectors is None or len(self.vectors) == 0:
            return False

        dimension = int(self.vectors.shape[1])
        base_name = os.getenv("QDRANT_COLLECTION_NAME", DEFAULT_QDRANT_COLLECTION)
        self.qdrant_collection_name = _sanitize_index_name(base_name, dimension)

        try:
            from qdrant_client import models

            client = _get_qdrant_client()
            if not client.collection_exists(self.qdrant_collection_name):
                client.create_collection(
                    collection_name=self.qdrant_collection_name,
                    vectors_config=models.VectorParams(
                        size=dimension,
                        distance=models.Distance.COSINE,
                    ),
                )

            points = [
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{self.doc_id}:{idx}")),
                    vector=self.vectors[idx].tolist(),
                    payload={
                        "doc_id": self.doc_id,
                        "doc_name": self.doc_name,
                        "chunk_index": idx,
                        "text": chunk,
                    },
                )
                for idx, chunk in enumerate(self.chunks)
            ]

            for start in range(0, len(points), MAX_QDRANT_BATCH_SIZE):
                client.upsert(
                    collection_name=self.qdrant_collection_name,
                    points=points[start : start + MAX_QDRANT_BATCH_SIZE],
                )

            self._qdrant_client = client
            self.backend = "qdrant"
            self.qdrant_error = None
            print(
                f"[Jurisight] Indexed {len(points)} chunks into Qdrant "
                f"collection '{self.qdrant_collection_name}'."
            )
            return True
        except Exception as exc:
            self.qdrant_error = str(exc)
            self._qdrant_client = None
            self.backend = "numpy_cosine"
            print(
                f"[Jurisight] Qdrant unavailable ({exc}); "
                "using in-memory cosine fallback."
            )
            return False

    def _query_qdrant(self, query_vector: np.ndarray, top_k: int) -> list[dict]:
        from qdrant_client import models

        response = self._qdrant_client.query_points(
            collection_name=self.qdrant_collection_name,
            query=query_vector.tolist(),
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=self.doc_id),
                    )
                ]
            ),
            limit=top_k,
            with_payload=True,
        )
        formatted = []
        for point in getattr(response, "points", []) or []:
            payload = point.payload or {}
            chunk_idx = payload.get("chunk_index", -1)
            text = payload.get("text")
            if not text and isinstance(chunk_idx, int) and 0 <= chunk_idx < len(self.chunks):
                text = self.chunks[chunk_idx]
            if text:
                formatted.append(
                    {
                        "text": text,
                        "score": round(float(getattr(point, "score", 0.0)), 4),
                        "chunk_index": chunk_idx if isinstance(chunk_idx, int) else -1,
                        "backend": "qdrant",
                    }
                )
        return formatted[:top_k]

    def search_with_scores(self, query: str, k: int = 4) -> list[dict]:
        """Retrieve top-k chunks along with similarity scores and chunk indices."""
        if not self.chunks:
            return []

        top_k = max(1, min(k, len(self.chunks)))

        if self.model is not None:
            q = self.model.encode([query], normalize_embeddings=True)[0]

            if self.backend == "endee" and self._endee_index is not None:
                try:
                    results = self._endee_index.query(
                        vector=q.tolist(),
                        top_k=top_k,
                        filter=[{"doc_id": {"$eq": self.doc_id}}],
                    )
                    formatted = []
                    for item in results:
                        meta = item.get("meta") or {}
                        chunk_idx = meta.get("chunk_index")
                        text = meta.get("text")
                        if not text and isinstance(chunk_idx, int) and 0 <= chunk_idx < len(self.chunks):
                            text = self.chunks[chunk_idx]
                        if text:
                            formatted.append(
                                {
                                    "text": text,
                                    "score": round(float(item.get("similarity", 0.0)), 4),
                                    "chunk_index": chunk_idx if isinstance(chunk_idx, int) else -1,
                                    "backend": "endee",
                                }
                            )
                    if formatted:
                        return formatted[:top_k]
                except Exception as exc:
                    self.endee_error = str(exc)
                    print(f"[Jurisight] Endee query failed ({exc}); checking Qdrant/numpy fallback.")

            if self.backend == "qdrant" and self._qdrant_client is not None:
                try:
                    formatted = self._query_qdrant(q, top_k)
                    if formatted:
                        return formatted
                except Exception as exc:
                    self.qdrant_error = str(exc)
                    print(f"[Jurisight] Qdrant query failed ({exc}); falling back to numpy cosine.")

            if self.vectors is not None:
                sims = np.dot(self.vectors, q)
                ids = np.argsort(sims)[::-1][:top_k]
                return [
                    {
                        "text": self.chunks[int(i)],
                        "score": round(float(sims[int(i)]), 4),
                        "chunk_index": int(i),
                        "backend": "numpy_cosine",
                    }
                    for i in ids
                ]

        # Lightweight keyword-based fallback
        terms = set(query.lower().split())
        total_terms = max(len(terms), 1)
        ranked = sorted(
            (
                (sum(term in chunk.lower() for term in terms), idx, chunk)
                for idx, chunk in enumerate(self.chunks)
            ),
            key=lambda x: x[0],
            reverse=True,
        )
        matched = [
            {
                "text": chunk,
                "score": round(score / total_terms, 4),
                "chunk_index": idx,
                "backend": "keyword",
            }
            for score, idx, chunk in ranked[:top_k]
            if score > 0
        ]
        if matched:
            return matched

        return [
            {
                "text": chunk,
                "score": 0.0,
                "chunk_index": idx,
                "backend": "keyword",
            }
            for idx, chunk in enumerate(self.chunks[:top_k])
        ]

    def search(self, query: str, k: int = 4) -> list[str]:
        """Return top-k chunk texts matching the query."""
        return [item["text"] for item in self.search_with_scores(query, k=k)]

    def delete(self):
        """Remove this document's vectors from Endee or Qdrant if indexed there."""
        if self._endee_index is not None:
            try:
                self._endee_index.delete_with_filter({"doc_id": {"$eq": self.doc_id}})
            except Exception as exc:
                print(f"[Jurisight] Failed to delete Endee vectors for {self.doc_id}: {exc}")

        if self._qdrant_client is not None and self.qdrant_collection_name:
            try:
                from qdrant_client import models

                self._qdrant_client.delete(
                    collection_name=self.qdrant_collection_name,
                    points_selector=models.FilterSelector(
                        filter=models.Filter(
                            must=[
                                models.FieldCondition(
                                    key="doc_id",
                                    match=models.MatchValue(value=self.doc_id),
                                )
                            ]
                        )
                    ),
                )
            except Exception as exc:
                print(f"[Jurisight] Failed to delete Qdrant vectors for {self.doc_id}: {exc}")
