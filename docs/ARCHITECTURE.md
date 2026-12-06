# 架构与核心设计 · `pharma_gmp_rag` · 制药厂生产规范对话检索与车间密级修订失效引擎

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：面向质量受权人（QP）多轮偏差问询，通过 SQLite WAL 账本与 CAS 乐观锁维护生产 SOP 修订链及 `[effective_from, retired_at)` 半开 UTC 生效区间，在检索前执行车间密级 ACL 前置过滤与作废 SOP 拦截，采用 Okapi BM25 + 48 维字符三元组致密向量加权 RRF 融合、Max-shifted Softmax 校准、摘要绑定缓存自动失效及原文 Unicode 逐句偏移核验。
- **业务场景**：制药厂质量受权人及各洁净车间主管提交偏差对话问询与拟发布处置结论，系统阻断跨车间越权检索与作废 SOP 引用，输出逐句合规核验报告并写入 WAL 审计台账。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| 多轮问询消解 (`qa_turn_resolver`) | 解析多轮偏差实体指代并保留原文 Unicode 字符偏移 | `src/pharma_gmp_rag/qa_turn_resolver/coref_rewriter.py` `src/pharma_gmp_rag/qa_turn_resolver/contracts.py` `src/pharma_gmp_rag/qa_turn_resolver/service.py` | `tests/test_qa_turn_resolver.py` |
| 车间密级门控 (`suite_clearance_acl`) | 编译车间层级与时效授权矩阵，管理跨车间临时委派登记簿（签发/吊销/快照），生成检索前置过滤条件 | `src/pharma_gmp_rag/suite_clearance_acl/clearance_matrix.py` `src/pharma_gmp_rag/suite_clearance_acl/delegation_registry.py` `src/pharma_gmp_rag/suite_clearance_acl/contracts.py` `src/pharma_gmp_rag/suite_clearance_acl/service.py` | `tests/test_suite_clearance_acl.py` `tests/test_delegation_lifecycle.py` |
| 修订链账本 (`sop_version_chain`) | 注册 SOP 版本、核验 UTC 区间互斥并执行 CAS 状态流转 | `src/pharma_gmp_rag/sop_version_chain/chain_ledger.py` `src/pharma_gmp_rag/sop_version_chain/contracts.py` `src/pharma_gmp_rag/sop_version_chain/service.py` | `tests/test_sop_version_chain.py` |
| 作废条款拦截 (`retired_sop_shield`) | 按问询 UTC 时点拦截作废/被替代 SOP 并提示后继现行版本 | `src/pharma_gmp_rag/retired_sop_shield/obsolete_guard.py` `src/pharma_gmp_rag/retired_sop_shield/contracts.py` `src/pharma_gmp_rag/retired_sop_shield/service.py` | `tests/test_retired_sop_shield.py` |
| 混合检索融合 (`batch_doc_retriever`) | 执行 ACL 前置过滤后的 BM25 + 致密余弦 RRF 融合与批量检索 | `src/pharma_gmp_rag/batch_doc_retriever/hybrid_fusion.py` `src/pharma_gmp_rag/batch_doc_retriever/contracts.py` `src/pharma_gmp_rag/batch_doc_retriever/service.py` | `tests/test_batch_doc_retriever.py` |
| 逐句引用核验 (`clause_ground_check`) | 逐句核验处置声明与原文偏移及现行条款蕴含覆盖率 | `src/pharma_gmp_rag/clause_ground_check/offset_verifier.py` `src/pharma_gmp_rag/clause_ground_check/contracts.py` `src/pharma_gmp_rag/clause_ground_check/service.py` | `tests/test_clause_ground_check.py` |
| 合规证据台账 (`gmp_evidence_store`) | 持久化逐句核验报告至 WAL 账本并执行跨版历史重放对账 | `src/pharma_gmp_rag/gmp_evidence_store/evidence_ledger.py` `src/pharma_gmp_rag/gmp_evidence_store/contracts.py` `src/pharma_gmp_rag/gmp_evidence_store/service.py` | `tests/test_gmp_evidence_store.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | 同系列两版 SOP 的 UTC 生效区间重叠或在边界时点误命中旧版：采用半开区间 `[effective_from, retired_at)` 交集校验与时点过滤 | `src/pharma_gmp_rag/sop_version_chain/chain_ledger.py:36` | `tests/test_sop_version_chain.py::TestSopVersionChain::test_overlapping_utc_windows_rejected` |
| INV-02 | 并发修订/作废提交覆盖已推进的 SOP 状态：SQLite WAL 事务内 CAS 校验 `expected_lock_seq`，冲突抛出 409 | `src/pharma_gmp_rag/core/gmp_sqlite.py:249` | `tests/test_sop_version_chain.py::TestSopVersionChain::test_cas_transition_rejects_stale_lock_seq` |
| INV-03 | 极端对数几率 `±500` 直接计算指数：Max-shifted `stable_logsumexp` 与 `stable_softmax` 平移归一 | `src/pharma_gmp_rag/batch_doc_retriever/hybrid_fusion.py:17` | `tests/test_batch_doc_retriever.py::TestBatchDocRetriever::test_extreme_logits_logsumexp_and_softmax_precision` |
| INV-04 | 先做全库向量 Top-K 召回再做车间权限后置过滤：在存储边界先执行 `suite_clearance_acl` 前置过滤再排序截断 | `src/pharma_gmp_rag/suite_clearance_acl/clearance_matrix.py:133` | `tests/test_suite_clearance_acl.py::TestSuiteClearanceAcl::test_prefilter_blocks_cross_suite_before_ranking` |
| INV-05 | 全角字符、Emoji 与组合变音符混排导致条款引用切片偏位：先在原串提取 `[raw_start, raw_end)` 精确切片再做独立规整 | `src/pharma_gmp_rag/qa_turn_resolver/coref_rewriter.py:43` | `tests/test_qa_turn_resolver.py::TestQaTurnResolver::test_unicode_fullwidth_and_combining_span_alignment` |
| INV-06 | BM25 与余弦相似度量纲不同直接线性相加：采用加权 RRF 倒数排名融合并以 `clause_id` 作确定性平局决胜 | `src/pharma_gmp_rag/batch_doc_retriever/hybrid_fusion.py:114` | `tests/test_batch_doc_retriever.py::TestBatchDocRetriever::test_hybrid_rrf_fuses_dense_and_lexical_deterministically` |
| INV-07 | 批量查询或输入文档顺序扰动引起打分/排序漂移：按 `clause_id` 规范排序后再计算并保证单条与批量结果一致 | `src/pharma_gmp_rag/batch_doc_retriever/hybrid_fusion.py:114` | `tests/test_batch_doc_retriever.py::TestBatchDocRetriever::test_batch_and_permutation_invariance` |
| INV-08 | SOP 作废换版或检索超参变更后仍命中旧缓存：缓存键绑定 `SHA-256(code_version, acl_digest, corpus_digest, policy_digest)` 自动失效 | `src/pharma_gmp_rag/batch_doc_retriever/hybrid_fusion.py:90` | `tests/test_batch_doc_retriever.py::TestBatchDocRetriever::test_cache_invalidated_on_sop_retirement_and_policy_change` |
| INV-09 | 委派密级高于岗位时按岗位全局封顶会删空放行条款、按委派单全局放开会越权扩散：岗位本职车间按岗位封顶，生效委派单仅放开被委派车间；前置过滤与单条鉴权共用同一每车间封顶 | `src/pharma_gmp_rag/suite_clearance_acl/clearance_matrix.py` | `tests/test_suite_clearance_acl.py::TestDelegationCeilingAdjudication::test_prefilter_and_single_clause_share_one_ceiling` |
| INV-10 | 委派吊销后旧缓存仍召回受限条款、事后吊销被回放溯及既往：登记簿签发/吊销推进 `revision` 并清空缓存，审计内嵌 `DelegationSnapshot`，原时点回放以快照为权威 | `src/pharma_gmp_rag/suite_clearance_acl/delegation_registry.py` `src/pharma_gmp_rag/gmp_evidence_store/evidence_ledger.py` | `tests/test_delegation_lifecycle.py::TestDelegationLifecycle::test_audit_snapshot_replays_valid_delegation_after_revocation` |
