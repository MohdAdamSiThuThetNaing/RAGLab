"""
Retrieval engine.

Four pipelines, so they can be benchmarked against each other:
  bm25           : sparse keyword search (Qdrant sparse vectors, IDF modifier)
  dense          : semantic search (bi-encoder embeddings, cosine)
  hybrid         : dense + bm25 fused with Reciprocal Rank Fusion
  hybrid+rerank  : hybrid candidates re-scored by a cross-encoder
"""
import time
from dataclasses import dataclass, field

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from .config import settings
from .ingest import Chunk

MODES = ["bm25", "dense", "hybrid", "hybrid+rerank"]


@dataclass
class Hit:
    id: str
    doc: str
    page: int
    text: str
    score: float = 0.0
    scores: dict = field(default_factory=dict)   # per-stage scores, for explainability


class Index:
    def __init__(self):
        self.client = QdrantClient(path=settings.qdrant_path)   # embedded mode, no server
        self._dense = self._sparse = self._reranker = None

    # ---------------------------------------------------------------- models (lazy)
    @property
    def dense(self):
        if self._dense is None:
            from fastembed import TextEmbedding
            self._dense = TextEmbedding(settings.dense_model)
        return self._dense

    @property
    def sparse(self):
        if self._sparse is None:
            from fastembed import SparseTextEmbedding
            self._sparse = SparseTextEmbedding(settings.sparse_model)
        return self._sparse

    @property
    def reranker(self):
        if self._reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._reranker = TextCrossEncoder(settings.rerank_model)
        return self._reranker

    def warmup(self):
        """Load all three models once (first run downloads them)."""
        list(self.dense.embed(["warmup"]))
        list(self.sparse.embed(["warmup"]))
        list(self.reranker.rerank("warmup", ["warmup"]))

    # ---------------------------------------------------------------- collection
    def exists(self) -> bool:
        return self.client.collection_exists(settings.collection)

    def reset(self):
        if self.exists():
            self.client.delete_collection(settings.collection)

    def count(self) -> int:
        return self.client.count(settings.collection).count if self.exists() else 0

    def _ensure(self):
        if not self.exists():
            dim = len(next(iter(self.dense.embed(["dim probe"]))))
            self.client.create_collection(
                settings.collection,
                vectors_config={"dense": VectorParams(size=dim, distance=Distance.COSINE)},
                sparse_vectors_config={"bm25": SparseVectorParams(modifier=Modifier.IDF)},
            )

    def add(self, chunks: list[Chunk], batch: int = 64) -> int:
        self._ensure()
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            texts = [c.text for c in part]
            dense = [v.tolist() for v in self.dense.embed(texts)]
            sparse = [SparseVector(indices=s.indices.tolist(), values=s.values.tolist())
                      for s in self.sparse.embed(texts)]
            self.client.upsert(settings.collection, points=[
                PointStruct(id=c.id, vector={"dense": d, "bm25": s},
                            payload={"doc": c.doc, "page": c.page, "text": c.text})
                for c, d, s in zip(part, dense, sparse)
            ])
        return len(chunks)

    def all_chunks(self) -> list[Hit]:
        if not self.exists():
            return []
        out, offset = [], None
        while True:
            points, offset = self.client.scroll(settings.collection, limit=256,
                                                offset=offset, with_payload=True)
            out += [Hit(id=str(p.id), doc=p.payload["doc"], page=p.payload["page"],
                        text=p.payload["text"]) for p in points]
            if offset is None:
                return out

    # ---------------------------------------------------------------- retrievers
    def _to_hits(self, points, stage):
        hits = []
        for p in points:
            h = Hit(id=str(p.id), doc=p.payload["doc"], page=p.payload["page"],
                    text=p.payload["text"], score=float(p.score))
            h.scores[stage] = round(float(p.score), 4)
            hits.append(h)
        return hits

    def search_dense(self, query: str, k: int) -> list[Hit]:
        vec = next(iter(self.dense.query_embed(query))).tolist()
        res = self.client.query_points(settings.collection, query=vec, using="dense",
                                       limit=k, with_payload=True)
        return self._to_hits(res.points, "dense")

    def search_bm25(self, query: str, k: int) -> list[Hit]:
        s = next(iter(self.sparse.query_embed(query)))
        vec = SparseVector(indices=s.indices.tolist(), values=s.values.tolist())
        res = self.client.query_points(settings.collection, query=vec, using="bm25",
                                       limit=k, with_payload=True)
        return self._to_hits(res.points, "bm25")

    def search_hybrid(self, query: str, k: int) -> list[Hit]:
        """Reciprocal Rank Fusion: score = Σ 1 / (rrf_k + rank). Rank-based, so the very
        different score scales of BM25 and cosine similarity don't matter."""
        n = settings.candidate_k
        fused: dict[str, Hit] = {}
        for hits in (self.search_dense(query, n), self.search_bm25(query, n)):
            for rank, h in enumerate(hits, 1):
                cur = fused.setdefault(h.id, Hit(id=h.id, doc=h.doc, page=h.page, text=h.text))
                cur.scores.update(h.scores)
                cur.score += 1.0 / (settings.rrf_k + rank)
        ranked = sorted(fused.values(), key=lambda h: h.score, reverse=True)[:k]
        for h in ranked:
            h.scores["rrf"] = round(h.score, 5)
        return ranked

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        """Cross-encoder reads (query, passage) together — slower but far more precise
        than comparing two independent embeddings."""
        if not hits:
            return []
        scores = list(self.reranker.rerank(query, [h.text for h in hits]))
        for h, s in zip(hits, scores):
            h.score = float(s)
            h.scores["rerank"] = round(float(s), 3)
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]

    def retrieve(self, query: str, mode: str = "hybrid+rerank", k: int = 5):
        """Returns (hits, timings_ms)."""
        t: dict[str, float] = {}
        start = time.perf_counter()
        if mode == "bm25":
            hits = self.search_bm25(query, k)
        elif mode == "dense":
            hits = self.search_dense(query, k)
        elif mode == "hybrid":
            hits = self.search_hybrid(query, k)
        elif mode == "hybrid+rerank":
            cands = self.search_hybrid(query, settings.candidate_k)
            t["retrieve_ms"] = (time.perf_counter() - start) * 1000
            r0 = time.perf_counter()
            hits = self.rerank(query, cands, k)
            t["rerank_ms"] = (time.perf_counter() - r0) * 1000
        else:
            raise ValueError(f"unknown mode {mode}")
        t.setdefault("retrieve_ms", (time.perf_counter() - start) * 1000)
        t["total_ms"] = (time.perf_counter() - start) * 1000
        return hits, {key: round(v, 1) for key, v in t.items()}
