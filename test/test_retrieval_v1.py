"""Focused tests for the RAG retrieval quality V1 behavior."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class RetrievalGateTests(unittest.TestCase):
    def test_accepts_when_top1_and_relevant_count_pass_thresholds(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        decision = evaluate_retrieval_gate(
            [{"id": 1, "doc_id": "a", "rerank_score": 0.60}],
            retry_count=0,
            max_retries=2,
            reranker_available=True,
        )

        self.assertEqual(decision["action"], "accept")
        self.assertEqual(decision["metrics"]["relevant_count"], 1)

    def test_retries_empty_candidates_then_abstains_after_limit(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        retry = evaluate_retrieval_gate([], retry_count=0, max_retries=2)
        abstain = evaluate_retrieval_gate([], retry_count=2, max_retries=2)

        self.assertEqual(retry["action"], "retry")
        self.assertEqual(retry["suggested_strategy"], "hyde")
        self.assertEqual(abstain["action"], "abstain")

    def test_enforce_mode_abstains_when_reranker_is_unavailable(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        decision = evaluate_retrieval_gate(
            [{"id": 1, "score": 1.0}],
            reranker_available=False,
            gate_mode="enforce",
        )

        self.assertEqual(decision["action"], "abstain")
        self.assertIn("reranker_unavailable", decision["reason_codes"])

    def test_observe_mode_records_unavailable_reranker_but_allows_generation(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        decision = evaluate_retrieval_gate(
            [{"id": 1, "score": 1.0}],
            reranker_available=False,
            gate_mode="observe",
        )

        self.assertEqual(decision["action"], "accept")
        self.assertIn("would_abstain", decision["reason_codes"])

    def test_low_top1_uses_step_back_after_first_retry(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        decision = evaluate_retrieval_gate(
            [{"id": 1, "rerank_score": 0.59}],
            retry_count=1,
            max_retries=2,
            reranker_available=True,
        )

        self.assertEqual(decision["action"], "retry")
        self.assertEqual(decision["suggested_strategy"], "step_back")


class RerankerTests(unittest.IsolatedAsyncioTestCase):
    async def test_cross_encoder_is_lazy_and_scores_are_sigmoid_normalized(self):
        from core.reranker import CrossEncoderReranker

        calls = []

        class FakeModel:
            def predict(self, pairs, **kwargs):
                calls.append((pairs, kwargs))
                return [0.0, math.log(3)]

        model_builds = []

        def build_model(*args, **kwargs):
            model_builds.append((args, kwargs))
            return FakeModel()

        reranker = CrossEncoderReranker(
            enabled=True,
            model_name="fake-model",
            batch_size=2,
            model_factory=build_model,
        )

        self.assertEqual(model_builds, [])
        ranked = await reranker.rerank(
            "query",
            [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}],
        )

        self.assertEqual(len(model_builds), 1)
        self.assertEqual(calls[0][0], [("query", "a"), ("query", "b")])
        self.assertEqual(calls[0][1]["activation_fn"](2.0), 2.0)
        self.assertAlmostEqual(ranked[0]["rerank_score"], 0.75, places=6)
        self.assertAlmostEqual(ranked[1]["rerank_score"], 0.5, places=6)
        self.assertEqual(ranked[0]["id"], 2)

    async def test_disabled_reranker_reports_unavailable(self):
        from core.reranker import CrossEncoderReranker, RerankerUnavailableError

        reranker = CrossEncoderReranker(enabled=False)

        with self.assertRaises(RerankerUnavailableError):
            await reranker.rerank("query", [{"id": 1, "text": "a"}])


class VectorStoreScoreTests(unittest.TestCase):
    def test_rrf_preserves_component_scores_without_mutating_inputs(self):
        from core.vectorestore import K12VectorStore

        store = object.__new__(K12VectorStore)
        dense = [{"id": 1, "text": "a", "score": 0.9, "dense_raw_score": 0.9}]
        sparse = [{"id": 1, "text": "a", "score": 12.0, "sparse_raw_score": 12.0}]

        fused = store._rrf_fusion(dense, sparse, top_k=1)

        self.assertEqual(fused[0]["fusion_score"], 1.0)
        self.assertEqual(fused[0]["score"], 1.0)
        self.assertEqual(fused[0]["dense_raw_score"], 0.9)
        self.assertEqual(fused[0]["sparse_raw_score"], 12.0)
        self.assertEqual(dense[0]["score"], 0.9)
        self.assertEqual(sparse[0]["score"], 12.0)

    def test_multi_query_fusion_does_not_collapse_distinct_docs_without_id(self):
        from core.strategies.multi_query import multi_query_fusion

        fused = multi_query_fusion(
            [
                [{"text": "不同片段A", "score": 0.9}],
                [{"text": "不同片段B", "score": 0.8}],
            ],
            top_k=10,
        )

        self.assertEqual(len(fused), 2)
        self.assertEqual({doc["text"] for doc in fused}, {"不同片段A", "不同片段B"})


class SparseMetadataFilterTests(unittest.TestCase):
    """BM25 稀疏检索必须和 Milvus 稠密检索一样遵守 subject/grade 过滤。"""

    DOCS = [
        {"id": 1, "chunk_text": "一元一次方程 移项 解法 步骤", "doc_id": "d1", "subject": "数学", "grade": "七年级", "source_file": "math7.md"},
        {"id": 2, "chunk_text": "一元一次方程 习题 及答案", "doc_id": "d2", "subject": "数学", "grade": "", "source_file": "math_no_grade.md"},
        {"id": 3, "chunk_text": "一元一次方程 例题 讲解", "doc_id": "d3", "subject": "数", "grade": "七年级", "source_file": "dirty_subject.md"},
        {"id": 4, "chunk_text": "分式方程 增根 检验", "doc_id": "d4", "subject": "数学", "grade": "八年级", "source_file": "math8.md"},
        {"id": 5, "chunk_text": "二次函数 抛物线 顶点", "doc_id": "d5", "subject": "数学", "grade": "九年级", "source_file": "math9.md"},
        {"id": 6, "chunk_text": "浮力 阿基米德 原理", "doc_id": "d6", "subject": "物理", "grade": "八年级", "source_file": "phys8.md"},
        {"id": 7, "chunk_text": "古诗词 鉴赏 意象", "doc_id": "d7", "subject": "语文", "grade": "七年级", "source_file": "cn7.md"},
        {"id": 8, "chunk_text": "现在完成时 用法", "doc_id": "d8", "subject": "英语", "grade": "八年级", "source_file": "en8.md"},
    ]

    QUERY = "一元一次方程的解法步骤"

    def _hybrid_ids(self, subject=None, grade=None):
        """只验证稀疏一路：把稠密检索短路为空，结果完全由 BM25 决定。"""
        from rank_bm25 import BM25Okapi

        from core.vectorestore import K12VectorStore

        store = object.__new__(K12VectorStore)
        store.bm25_docs = [dict(doc) for doc in self.DOCS]
        store.bm25_corpus = [store._tokenize(doc["chunk_text"]) for doc in store.bm25_docs]
        store.bm25 = BM25Okapi(store.bm25_corpus)
        store._dense_search = lambda query, filter_str, top_k: []

        results = store.hybrid_search(self.QUERY, subject=subject, grade=grade, top_k=10)
        return [doc["id"] for doc in results]

    def test_grade_filter_excludes_chunks_with_empty_grade(self):
        """上传时 grade 默认空串，这类切片不应通过任何年级过滤。"""
        self.assertEqual(self._hybrid_ids(subject="数学", grade="七年级"), [1])

    def test_subject_filter_requires_exact_match(self):
        """subject 为脏值（'数'）时不能被 '数学' 的过滤条件放行。"""
        self.assertEqual(self._hybrid_ids(subject="数学", grade=None), [1, 2])

    def test_no_filter_still_returns_all_keyword_hits(self):
        """不传过滤条件时行为不变，三个命中文档都保留。"""
        self.assertEqual(sorted(self._hybrid_ids(subject=None, grade=None)), [1, 2, 3])


if __name__ == "__main__":
    unittest.main(verbosity=2)
