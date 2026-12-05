# 检索正确性与服务性能优化需求文档

## 背景

2026-12-03 的全量代码走读发现 11 类问题，集中在三块：**服务性能（事件循环阻塞、BM25 全量重建）**、**检索正确性（BM25 过滤、Milvus 过滤表达式、子问题匹配）**、**工程健壮性（错误传播、上传限制、CORS）**。本 spec 只收录「不改架构、可回归验证」的批次；需要迁移或校准的项统一放入延后清单。

---

## 问题分析

### P0-1：入库/删除同步执行，阻塞整个事件循环

**现象**：上传文档、SQL 导入、删除文档期间，所有并发请求（含正在流式输出的会话）停摆。

**根因**：`services/document_service.py` 的 `upload_and_process` / `import_from_sql` / `delete_document` 在 async 上下文中直接调用同步的 `IngestionPipeline.process_file` / `process_sql` / `K12VectorStore.delete_by_doc_id`。切片 embedding（CPU 上可达数十秒）与 BM25 全量重建都在事件循环内执行。

**影响**：一次入库 = 全站卡顿一次；SSE 流式回答中途冻结。

### P0-2：BM25 全量重建 + 1 万条静默截断

**现象**：每次 `insert_chunks` / `delete_by_doc_id` 都触发 `_rebuild_bm25_index()`，全量 query（`limit=10000`）+ 全语料重新分词。

**影响**：入库耗时随数据量线性恶化；超过 1 万条后 BM25 只覆盖不确定的前 1 万条，稀疏召回静默劣化。

### P1-3：IVF_FLAT 使用了 HNSW 的搜索参数

**现象**：`core/vectorestore.py` `_dense_search` 传 `search_params={"params": {"ef": 10}}`。

**根因**：`ef` 是 HNSW 参数，IVF_FLAT 的探针参数是 `nprobe`，当前写法等于召回率从未调优。

### P1-4：BM25 过滤依赖子串巧合

**现象**：`_sparse_search` 用 `doc.get("subject") not in filter_str` 判断过滤，把元数据值当过滤表达式字符串的子串检查，仅对完整精确值碰巧成立。

### P1-5：Milvus 过滤表达式字符串拼接

**现象**：`hybrid_search` / `delete_by_doc_id` 用 f-string 把 `subject` / `grade` / `doc_id` 直接拼进表达式。值中含引号会报语法错误，构造值可注入 Milvus boolean 表达式（doc_id 来自 DELETE 路径参数，是用户可控输入）。

### P1-6：子问题来源三套匹配约定并存

**现象**：
- `graph.py` `_two_stage_rerank` / `_group_docs_by_sub_query`：`item in source` 子串匹配；
- `retrieval_quality.py` `_source_matches_query`：分号切分后 `query in parts or query in source`（后者又是子串）；
- 检索端 `retriever.py`：exact 赋值，`decomposition.py` merge 时用 `"; "` 拼接多来源。

**影响**：子问题互为前缀（"什么是浮力" ⊂ "什么是浮力的原理"）时同一 doc 被分进多个组：双重 rerank、占两份 `SUB_RERANK_TOP_K` 配额、子答案生成重复引用；门控覆盖统计也可能重复计数。

### P1-7：流式生成失败会追加 mock 回答污染记录

**现象**：`generator.py` `llm_generate_stream` 异常时先 yield 异常文本，再 yield 完整 `_mock_answer`，两者都会进入回答、`qa_records` 与 `auto_eval_samples`。

### P2-8：复杂问题合成阶段不流式

**现象**：子答案并行生成后，`synthesize_final_answer` 用 `ainvoke` 一次性返回再整段 emit，合成阶段（30s+）用户无任何输出。

### P2-9：chunk_index 计算后丢弃

**现象**：`chunker.py` 为每个切片生成 `chunk_index`，但 `insert_chunks` 未写入 Milvus。集合开启了 `enable_dynamic_field`，补写无需 schema 迁移。

### P2-10：意图关键词优先级颠倒

**现象**：`keyword_matcher.py` educational 列在 technical/chitchat 之前，且含「如何」「是什么」等万能词。「API是什么」「如何安装Python」被短路进 RAG，消耗分类 + 多轮检索后才拒答。

### P3-11：工程健壮性杂项

- `/api/v1/rag/ask` 异常时返回 HTTP 200 + body `code=500`，网关/监控不可见；
- 上传无大小限制，`await file.read()` 全量进内存；
- CORS `allow_origins=["*"]` 与 `allow_credentials=True` 组合无效且不安全；
- 检索热路径每次打 3 条 INFO 日志；
- `SYSTEM_PROMPT_TEMPLATE` 含 `## 问题 {query}`，`llm_generate_stream` 又 append 一条 `HumanMessage(query)`，query 在 prompt 中重复两份。

---

## 优化目标

1. 入库 / 删除期间其它请求零阻塞（事件循环不被同步推理占用）
2. BM25 行为可配置、超限可观测；稠密检索参数与索引类型匹配
3. 检索过滤与子问题匹配全部改为确定性精确匹配，消除子串巧合
4. 流式失败不污染回答与评估样本；复杂问题合成阶段有流式输出
5. 全部回归测试（`./edu-rag test` + graph/retrieval 单测）通过

---

## 需求方案

### 需求 1：入库路径移出事件循环 — 对应 P0-1

`document_service` 三处调用包 `asyncio.to_thread`：

```python
result = await asyncio.to_thread(
    self.pipeline.process_file, file_path=..., subject=..., ...
)
```

覆盖 `upload_and_process`（process_file）、`import_from_sql`（process_sql）、`delete_document`（delete_by_doc_id，含 BM25 重建）。检索路径的单次 `embed_query`（bge-small CPU 上约 10~30ms）暂不动，理由见延后清单。

### 需求 2：BM25 上限配置化 + nprobe 修正 — 对应 P0-2 / P1-3

- 新增 `BM25_MAX_DOCS`（默认 50000），`_rebuild_bm25_index` 用它作为 query limit，触顶时 warning 提示；
- 新增 `MILVUS_NPROBE`（默认 16），`_dense_search` 改为 `{"nprobe": settings.MILVUS_NPROBE}`。

### 需求 3：BM25 元数据预过滤 — 对应 P1-4

`_sparse_search` 不再解析 `filter_str`，改为接收 `subject` / `grade` 参数，在**索引位置层面**预筛：

```python
allowed = [i for i, d in enumerate(self.bm25_docs)
           if (not subject or d.get("subject") == subject)
           and (not grade or d.get("grade") == grade)]
```

BM25 打分仍在全量语料上算一次（O(N) 不变），只在取 top-k 时限制在 `allowed` 内。

### 需求 4：过滤值消毒 — 对应 P1-5

新增 `_sanitize_filter_value()`：去除 `'`、`"`、`\`（学科/年级等值中不含这些字符，出现即打 warning 并剔除）；`doc_id` 追加 `[A-Za-z0-9_-]` 白名单校验。不依赖 Milvus 转义语义。

### 需求 5：子问题精确匹配统一 — 对应 P1-6

统一约定为「**按 `"; "` 切分 + 精确相等**」：

- `graph.py` `_two_stage_rerank` / `_group_docs_by_sub_query`：`source.split(";")` 后 strip，按精确相等归组；
- `retrieval_quality.py` `_source_matches_query`：删除 `or query in source` 子串兜底。

### 需求 6：流式错误与合成流式化 — 对应 P1-7 / P2-8

- `llm_generate_stream`：记录是否已有 token 产出；异常时无输出 → yield 一条固定错误提示，已有输出 → yield `"\n[回答生成中断]"`，**不再追加 mock**；
- 新增 `synthesize_final_answer_stream`（astream 逐 token），`generate_node` 复杂路径改为逐 token emit；`synthesize_final_answer` 保留（评估线使用）。

### 需求 7：意图关键词 technical 前置 — 对应 P2-10

`KEYWORD_INTENT_MAP` 中 technical 移到 educational 之前。greeting/command 仍在最前。

### 需求 8：工程杂项 — 对应 P3-11 / P2-9

- `chunk_index` 写入 Milvus（dynamic field）并加入 `output_fields`；
- `/ask` 异常返回 `JSONResponse(status_code=500)` + 原 envelope（前端按 `code!==0` 展示，不受影响）；
- 新增 `MAX_UPLOAD_SIZE_MB`（默认 50），上传前置校验；
- 新增 `CORS_ALLOW_ORIGINS`（默认 `*`）；通配符时 `allow_credentials=False`；
- 热路径 INFO → DEBUG；系统 prompt 移除重复的 `## 问题` 段；
- `requirements.txt` 增加 `jieba`，`_tokenize` 优先 jieba（`cut_for_search`），不可用时回退现有二元组实现。

---

## 延后清单（本批不做）

| 项 | 理由 |
|----|------|
| Milvus sparse vector 替代本地 BM25 | 架构迁移，需重建集合与数据迁移 |
| weighted RRF（`DENSE_WEIGHT/SPARSE_WEIGHT`） | 改变排序行为，需检索评估线校准后才能上 |
| jieba 之外的分词升级 / 检索评估回归 | 依赖真实标注集 |
| content_hash 上传去重 | documents 表迁移 |
| MemorySaver 淘汰策略 | 需自定义 checkpointer 包装 |
| 检索链路 async 化（含 evaluation 同步调用点） | 涉及 retriever/evaluation/测试三方重构，收益为每次查询 10~30ms |
| requirements lock | 需在干净环境生成 |
| `datetime.utcnow` 替换 | 需统一 naive/aware 策略，避免 SQLite 读写不一致 |

---

## 验收标准

1. `python -m compileall` 全绿；
2. `test/test_graph_v1.py`、`test/test_retrieval_evaluation.py`、`test/test_cleaner.py --unit-only`、`test/test_refactor_smoke.py` 通过；
3. 新增 `test/test_retrieval_optimization_v1.py` 覆盖：过滤值消毒、BM25 预过滤、子问题精确匹配、流式错误路径、上传大小限制；
4. `test_graph_v1.py` 合成节点测试同步更新为流式 patch。

---

## 执行结果（2026-12-04）

全部落地，测试 161 项全绿：

| 套件 | 结果 |
|------|------|
| `test_retrieval_optimization_v1.py`（本批新增） | 17 ✓ |
| `test_graph_v1.py`（合成流式 patch 更新） | 13 ✓ |
| `test_cleaner.py --unit-only` / `test_strategies.py --unit-only` | 47 ✓ / 33 ✓ |
| `test_refactor_smoke.py` | 6 ✓ |
| `test_complex_question.py` / `test_retrieval_v1.py` | 15 ✓ / 9 ✓ |
| `test_retrieval_evaluation.py` / `test_auto_eval_samples.py` / `test_project_cli.py` | 4 ✓ / 9 ✓ / 8 ✓ |
| `python -m compileall`（全模块） | ✓ |

额外修复的两个测试环境问题（非本批引入）：

1. `test_refactor_smoke.py` 路由断言在新版 FastAPI（>=0.129，`_IncludedRouter` 包装）下失效，改用 `app.openapi()["paths"]` 断言；
2. `unstructured` 首次加载会向 `transform.unstructured.io` 发遥测 beacon，国内网络下挂起数分钟，测试运行时设置 `UNSTRUCTURED_DISABLE_NOTICE=1` 屏蔽。

环境备注：本机 Homebrew Python 3.15 无 scipy/pymilvus wheel，测试环境用 uv + npmmirror 的 python-build-standalone 安装 Python 3.13.18（`.venv`）。

---

## 端到端验证（2026-12-05）

搭建方式：本地 mock LLM（OpenAI 兼容 SSE，`edu-rag-e2e/mock_llm.py`，仓库外）+ 真实 embedding/reranker（bge-small-zh-v1.5 / bge-reranker-base，hf-mirror 手动下载至 `edu-rag-e2e/models/`）+ Milvus Lite + FastAPI 真实服务。

**验证通过项**：

| 项 | 结果 |
|----|------|
| 上传 MD/TXT/PDF 入库（清洗/切片/向量化/BM25 重建） | ✓ |
| 非流式问答：真 rerank 分数 0.998/0.999，enforce 门控 accept，引用与 subject 过滤精确 | ✓ |
| 流式问答：status×2 → 7 个增量 token → done，done.answer 与 token 拼接一致 | ✓ |
| 复杂问题：拆解 2 子问题 → 子问题感知重排 → coverage 2/2 → 合成阶段 6 个增量 token 流式到达 | ✓ |
| 空召回拒答：subject 无文档 → retry 耗尽 → abstain（done 带拒答文案，不产 token） | ✓ |
| 注入消毒：`subject="数学' or subject != '"` → warning 触发、无 500、无数据泄露 | ✓ |
| 删除链路：row_count 8 → 5，向量真实删除 | ✓ |
| 闲聊分支：greeting 关键词短路，SSE 正常 | ✓ |

**E2E 新发现并修复的 3 个存量 bug**：

1. `BM25_MAX_DOCS=50000` 超出 Milvus Lite 单次 query 上限 16384，BM25 重建直接报错导致稀疏检索永久为空 → 默认值改 16384 并 clamp + warning（更大语料需 query_iterator 分页，记入延后清单）；
2. **删除文档从不删除向量**：chunker 每次入库生成新 `doc_id`，与 documents 表主键不一致，`delete_by_doc_id` 永远匹配不到 → 记录 ID 贯穿 `split_documents` / `process_file` / `process_sql`（存量库中的孤儿向量需重建 collection 才能清理）；
3. `insert_chunks` 对 `MilvusClient.insert` 返回的 `OmitZeroDict` 直接 `len()`，响应里 inserted_ids 恒为 3 → 按 `insert_count` 字段取值。

**验证环境踩坑记录**：Milvus Lite 路径必须用绝对路径（相对路径会落到临时目录 sock 连接失败）；Python 3.13 venv 需 `setuptools<81`（milvus_lite 依赖 pkg_resources，新 setuptools 已移除）。

回归测试复跑（含 E2E 修复后）：36（optimization+graph+smoke）+ 47（cleaner）+ 33（strategies）+ 4 套件全过，compileall 通过。
