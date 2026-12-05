"""检索正确性与服务性能优化（v1）回归测试。

覆盖 docs/superpowers/spec/retrieval-performance-optimization.md 的验收项：
- 过滤值消毒与 doc_id 白名单
- BM25 元数据精确预过滤
- 子问题来源精确匹配（消除前缀包含重复分组）
- 流式生成失败不追加 mock 回答
- /ask 异常返回 HTTP 500 envelope、上传超限返回 413
"""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class SanitizeFilterValueTests(unittest.TestCase):
    def test_strips_quotes_and_backslashes(self):
        from core.vectorestore import _sanitize_filter_value

        self.assertEqual(_sanitize_filter_value("数'学", "subject"), "数学")
        self.assertEqual(_sanitize_filter_value('a"b\\c', "grade"), "abc")
        self.assertEqual(_sanitize_filter_value("七年级", "grade"), "七年级")


class DeleteDocIdValidationTests(unittest.TestCase):
    def test_rejects_injection_payload(self):
        from core.vectorestore import K12VectorStore

        store = object.__new__(K12VectorStore)
        with self.assertRaises(ValueError):
            store.delete_by_doc_id("x' or doc_id != '")
        with self.assertRaises(ValueError):
            store.delete_by_doc_id("a b")


class SparsePrefilterTests(unittest.TestCase):
    """BM25 过滤必须是元数据精确相等，而不是对 filter 字符串的子串匹配。"""

    @staticmethod
    def _make_store():
        from core.vectorestore import K12VectorStore
        from rank_bm25 import BM25Okapi

        docs = [
            {"id": 1, "chunk_text": "一元一次方程的解法步骤", "subject": "数学", "grade": "七年级"},
            {"id": 2, "chunk_text": "高等数学中的方程与函数", "subject": "高等数学", "grade": "大一"},
            # 语料需保证查询词 df < N/2（BM25Okapi 经典 IDF 在 df=N/2 时为 0），
            # 因此补四条不含查询词的文档
            {"id": 3, "chunk_text": "浮力与密度的关系", "subject": "物理", "grade": "八年级"},
            {"id": 4, "chunk_text": "朱自清春的段落赏析", "subject": "语文", "grade": "七年级"},
            {"id": 5, "chunk_text": "光合作用的过程与条件", "subject": "生物", "grade": "七年级"},
            {"id": 6, "chunk_text": "鸦片战争的历史背景", "subject": "历史", "grade": "八年级"},
        ]
        store = object.__new__(K12VectorStore)
        store.bm25_docs = docs
        store.bm25 = BM25Okapi([K12VectorStore._tokenize(d["chunk_text"]) for d in docs])
        return store

    def test_filter_matches_only_exact_subject(self):
        store = self._make_store()
        results = store._sparse_search("方程", subject="高等数学", grade=None, top_k=5)
        self.assertEqual([doc["id"] for doc in results], [2])

    def test_filter_substring_subject_does_not_leak(self):
        """旧实现对 filter 字符串做子串匹配，subject=数学 的文档会漏进 高等数学 过滤。"""
        store = self._make_store()
        results = store._sparse_search("方程", subject="高等数学", grade=None, top_k=5)
        self.assertNotIn(1, [doc["id"] for doc in results])

    def test_no_filter_returns_all_matches(self):
        store = self._make_store()
        results = store._sparse_search("方程", subject=None, grade=None, top_k=5)
        self.assertEqual({doc["id"] for doc in results}, {1, 2})

    def test_grade_filter(self):
        store = self._make_store()
        results = store._sparse_search("方程", subject=None, grade="大一", top_k=5)
        self.assertEqual([doc["id"] for doc in results], [2])


class SubQueryMatchTests(unittest.TestCase):
    def test_single_exact_match(self):
        from core.graph import _match_sub_queries

        self.assertEqual(_match_sub_queries("浮力", ["浮力", "压力"]), ["浮力"])

    def test_semicolon_joined_sources_match_both(self):
        from core.graph import _match_sub_queries

        self.assertEqual(
            _match_sub_queries("浮力; 压力", ["浮力", "压力"]),
            ["浮力", "压力"],
        )

    def test_prefix_collision_does_not_double_group(self):
        """「子问题A ⊂ 子问题B」时，来源为 B 的文档不能同时落进 A 组。"""
        from core.graph import _match_sub_queries

        matched = _match_sub_queries(
            "什么是浮力的原理",
            ["什么是浮力", "什么是浮力的原理"],
        )
        self.assertEqual(matched, ["什么是浮力的原理"])

    def test_unknown_source_kept_as_is(self):
        from core.graph import _match_sub_queries

        self.assertEqual(_match_sub_queries("重试新增查询", ["浮力"]), ["重试新增查询"])

    def test_empty_source(self):
        from core.graph import _match_sub_queries

        self.assertEqual(_match_sub_queries("", ["浮力"]), [])

    def test_gate_source_match_is_exact(self):
        from core.retrieval_quality import _source_matches_query

        self.assertTrue(_source_matches_query("浮力; 压力", "浮力"))
        self.assertFalse(_source_matches_query("什么是浮力的原理", "什么是浮力"))
        self.assertFalse(_source_matches_query("", "浮力"))


class StreamErrorTests(unittest.IsolatedAsyncioTestCase):
    async def test_failure_before_first_token_yields_error_only(self):
        from config import settings
        from core.nodes.generator import llm_generate_stream

        with (
            patch.object(settings, "LLM_API_KEY", "test-key"),
            patch("core.nodes.generator.get_chat_model", side_effect=RuntimeError("boom")),
        ):
            chunks = [token async for token in llm_generate_stream("问题", [])]

        self.assertEqual(len(chunks), 1)
        self.assertIn("请稍后重试", chunks[0])
        self.assertNotIn("根据检索到的资料", chunks[0])  # mock 回答不得出现

    async def test_failure_mid_stream_appends_marker_not_mock(self):
        from config import settings
        from core.nodes.generator import llm_generate_stream

        class ExplodingLLM:
            async def astream(self, messages):
                yield type("Chunk", (), {"content": "部分回答"})()
                raise RuntimeError("boom")

        with (
            patch.object(settings, "LLM_API_KEY", "test-key"),
            patch("core.nodes.generator.get_chat_model", return_value=ExplodingLLM()),
        ):
            chunks = [token async for token in llm_generate_stream("问题", [])]

        self.assertEqual(chunks, ["部分回答", "\n[回答生成中断，请稍后重试]"])


class SynthesisStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_synthesis_stream_falls_back_without_api_key(self):
        from config import settings
        from core.nodes.generator import synthesize_final_answer_stream

        with patch.object(settings, "LLM_API_KEY", ""):
            chunks = [
                token
                async for token in synthesize_final_answer_stream("原问题", [("子问题", "子答案")], [])
            ]

        self.assertEqual(len(chunks), 1)


class AskEndpointStatusTests(unittest.TestCase):
    @staticmethod
    def _build_app(rag_service):
        from main import AppState, create_app

        return create_app(
            app_state=AppState(
                vector_store=object(),
                rag_graph=object(),
                rag_service=rag_service,
                document_service=object(),
                knowledge_service=object(),
                analytics_service=object(),
            ),
            initialize_runtime=False,
        )

    def test_ask_exception_returns_http_500_envelope(self):
        from fastapi.testclient import TestClient

        class FailingService:
            async def ask(self, **kwargs):
                raise RuntimeError("boom")

        app = self._build_app(FailingService())
        response = TestClient(app).post("/api/v1/rag/ask", json={"query": "问题"})

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["code"], 500)

    def test_oversized_upload_rejected_with_413(self):
        from config import settings
        from fastapi.testclient import TestClient

        app = self._build_app(rag_service=object())
        with patch.object(settings, "MAX_UPLOAD_SIZE_MB", 0):
            response = TestClient(app).post(
                "/api/v1/documents/upload",
                files={"file": ("a.txt", "内容".encode("utf-8"))},
                data={"subject": "数学"},
            )

        self.assertEqual(response.status_code, 413)


if __name__ == "__main__":
    unittest.main(verbosity=2)
