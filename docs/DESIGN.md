# 系统设计文档 · 制药厂生产规范对话检索与车间密级失效（`pharma_gmp_rag`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：面向质量受权人（QP）多轮偏差问询，通过 SQLite WAL 账本与 CAS 乐观锁维护生产 SOP 修订链及 `[effective_from, retired_at)` 半开 UTC 生效区间，在检索前执行车间密级 ACL 前置过滤与作废 SOP 拦截，采用 Okapi BM25 + 48 维字符三元组致密向量加权 RRF 融合、Max-shifted Softmax 校准、摘要绑定缓存自动失效及原文 Unicode 逐句偏移核验。
- 使用者与场景：制药厂质量受权人及各洁净车间主管提交偏差对话问询与拟发布处置结论，系统阻断跨车间越权检索与作废 SOP 引用，输出逐句合规核验报告并写入 WAL 审计台账。
- **业务对象与输出**：对象：质量受权人多轮偏差问询与生产 SOP 版本链及车间 ACL；结果：严禁跨车间越权与失效 SOP 引用的逐句合规核验报告
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 多轮问询消解 (`qa_turn_resolver`) | 解析多轮偏差实体指代并保留原文 Unicode 字符偏移 | `POST /api/verify` | `src/pharma_gmp_rag/qa_turn_resolver/coref_rewriter.py` `src/pharma_gmp_rag/qa_turn_resolver/contracts.py` `src/pharma_gmp_rag/qa_turn_resolver/service.py` | `tests/test_qa_turn_resolver.py` |
| 车间密级门控 (`suite_clearance_acl`) | 编译车间层级与时效授权矩阵，生成检索前置过滤条件 | `POST /api/acl/check` | `src/pharma_gmp_rag/suite_clearance_acl/clearance_matrix.py` `src/pharma_gmp_rag/suite_clearance_acl/contracts.py` `src/pharma_gmp_rag/suite_clearance_acl/service.py` | `tests/test_suite_clearance_acl.py` |
| 修订链账本 (`sop_version_chain`) | 注册 SOP 版本、核验 UTC 区间互斥并执行 CAS 状态流转 | `GET /api/sops` | `src/pharma_gmp_rag/sop_version_chain/chain_ledger.py` `src/pharma_gmp_rag/sop_version_chain/contracts.py` `src/pharma_gmp_rag/sop_version_chain/service.py` | `tests/test_sop_version_chain.py` |
| 作废条款拦截 (`retired_sop_shield`) | 按问询 UTC 时点拦截作废/被替代 SOP 并提示后继现行版本 | `POST /api/retrieve` | `src/pharma_gmp_rag/retired_sop_shield/obsolete_guard.py` `src/pharma_gmp_rag/retired_sop_shield/contracts.py` `src/pharma_gmp_rag/retired_sop_shield/service.py` | `tests/test_retired_sop_shield.py` |
| 混合检索融合 (`batch_doc_retriever`) | 执行 ACL 前置过滤后的 BM25 + 致密余弦 RRF 融合与批量检索 | `POST /api/retrieve` | `src/pharma_gmp_rag/batch_doc_retriever/hybrid_fusion.py` `src/pharma_gmp_rag/batch_doc_retriever/contracts.py` `src/pharma_gmp_rag/batch_doc_retriever/service.py` | `tests/test_batch_doc_retriever.py` |
| 逐句引用核验 (`clause_ground_check`) | 逐句核验处置声明与原文偏移及现行条款蕴含覆盖率 | `POST /api/verify` | `src/pharma_gmp_rag/clause_ground_check/offset_verifier.py` `src/pharma_gmp_rag/clause_ground_check/contracts.py` `src/pharma_gmp_rag/clause_ground_check/service.py` | `tests/test_clause_ground_check.py` |
| 合规证据台账 (`gmp_evidence_store`) | 持久化逐句核验报告至 WAL 账本并执行跨版历史重放对账 | `GET /api/evidence/<audit_id>` | `src/pharma_gmp_rag/gmp_evidence_store/evidence_ledger.py` `src/pharma_gmp_rag/gmp_evidence_store/contracts.py` `src/pharma_gmp_rag/gmp_evidence_store/service.py` | `tests/test_gmp_evidence_store.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 版本生效时间窗重叠控制 | 同系列两版 SOP 的 UTC 生效区间重叠或在边界时点误命中旧版；直觉处理易导致：视入库顺序随机返回已替代 SOP 或漏检窗口冲突 | 采用半开区间 `[effective_from, retired_at)` 交集校验与时点过滤 | `src/pharma_gmp_rag/sop_version_chain/chain_ledger.py:36` | `tests/test_sop_version_chain.py::TestSopVersionChain::test_overlapping_utc_windows_rejected` |
| 并发更新乐观锁冲突拦截 | 并发修订/作废提交覆盖已推进的 SOP 状态；直觉处理易导致：后写请求无条件覆盖导致已作废规则回滚生效 | SQLite WAL 事务内 CAS 校验 `expected_lock_seq`，冲突抛出 409 | `src/pharma_gmp_rag/core/gmp_sqlite.py:249` | `tests/test_sop_version_chain.py::TestSopVersionChain::test_cas_transition_rejects_stale_lock_seq` |
| 极端得分数值溢出稳定性 | 极端对数几率 `±500` 直接计算指数；直觉处理易导致：发生 `inf`/`nan` 溢出或概率全零 | Max-shifted `stable_logsumexp` 与 `stable_softmax` 平移归一 | `src/pharma_gmp_rag/batch_doc_retriever/hybrid_fusion.py:17` | `tests/test_batch_doc_retriever.py::TestBatchDocRetriever::test_extreme_logits_logsumexp_and_softmax_precision` |
| 空集与零正样本安全评测 | 先做全库向量 Top-K 召回再做车间权限后置过滤；直觉处理易导致：高分越权条款挤占 Top-K 槽位导致跨车间泄露或本车间零召回 | 在存储边界先执行 `suite_clearance_acl` 前置过滤再排序截断 | `src/pharma_gmp_rag/suite_clearance_acl/clearance_matrix.py:133` | `tests/test_suite_clearance_acl.py::TestSuiteClearanceAcl::test_prefilter_blocks_cross_suite_before_ranking` |
| 多字节混排与偏移映射保真 | 全角字符、Emoji 与组合变音符混排导致条款引用切片偏位；直觉处理易导致：先 NFKC 折叠后按新索引回切原串造成偏移错位 | 先在原串提取 `[raw_start, raw_end)` 精确切片再做独立规整 | `src/pharma_gmp_rag/qa_turn_resolver/coref_rewriter.py:43` | `tests/test_qa_turn_resolver.py::TestQaTurnResolver::test_unicode_fullwidth_and_combining_span_alignment` |
| 多路异构分数融合与位置纠偏 | BM25 与余弦相似度量纲不同直接线性相加；直觉处理易导致：BM25 数值范围压制致密余弦相似度 | 采用加权 RRF 倒数排名融合并以 `clause_id` 作确定性平局决胜 | `src/pharma_gmp_rag/batch_doc_retriever/hybrid_fusion.py:114` | `tests/test_batch_doc_retriever.py::TestBatchDocRetriever::test_hybrid_rrf_fuses_dense_and_lexical_deterministically` |
| 单条与拼批推理结果一致性 | 批量查询或输入文档顺序扰动引起打分/排序漂移；直觉处理易导致：依输入列表顺序列举并受浮点累加顺序影响 | 按 `clause_id` 规范排序后再计算并保证单条与批量结果一致 | `src/pharma_gmp_rag/batch_doc_retriever/hybrid_fusion.py:114` | `tests/test_batch_doc_retriever.py::TestBatchDocRetriever::test_batch_and_permutation_invariance` |
| 版本与参数变更缓存自动失效 | SOP 作废换版或检索超参变更后仍命中旧缓存；直觉处理易导致：继续返回已作废条款或旧权重排序结果 | 缓存键绑定 `SHA-256(code_version, acl_digest, corpus_digest, policy_digest)` 自动失效 | `src/pharma_gmp_rag/batch_doc_retriever/hybrid_fusion.py:90` | `tests/test_batch_doc_retriever.py::TestBatchDocRetriever::test_cache_invalidated_on_sop_retirement_and_policy_change` |
| 委派密级高于岗位的统一封顶 | 按岗位全局封顶会把应急支援所需的高密级放行条款在存储边界删空，按委派单全局放开又会越权扩散到其它车间；直觉处理易导致：预过滤与单条鉴权各用一套上限给出矛盾裁决 | 岗位本职车间按岗位 `max_tier` 封顶，生效委派单仅把被委派车间封顶放开至委派 `max_tier`；前置过滤与单条鉴权共用 `effective_tier_by_suite` 同一上限 | `src/pharma_gmp_rag/suite_clearance_acl/clearance_matrix.py` | `tests/test_suite_clearance_acl.py::TestDelegationCeilingAdjudication::test_prefilter_and_single_clause_share_one_ceiling` |
| 委派吊销即时失效与原时点回放 | 吊销后旧缓存仍召回受限条款，或事后吊销被回放逻辑溯及既往地判当时有效委派失效；直觉处理易导致：越权泄露或合规结论被翻转 | 登记簿签发/吊销单调推进 `revision` 并触发缓存清空回调；审计内嵌 `DelegationSnapshot`，原 `query_ts` 回放以快照为权威，半开窗口与吊销时点按 UTC 裁决 | `src/pharma_gmp_rag/suite_clearance_acl/delegation_registry.py` `src/pharma_gmp_rag/gmp_evidence_store/evidence_ledger.py` | `tests/test_delegation_lifecycle.py::TestDelegationLifecycle::test_audit_snapshot_replays_valid_delegation_after_revocation` |

## 4. 核心不变式与一致性约束

- 权限隔离不变量：任意给定车间凭据检索结果中，绝不允许出现不在 `PreFilterSpec.allowed_suites` 内或超出该车间 `effective_tier_by_suite` 封顶的条款。
- 统一封顶不变量：存储边界前置过滤与单条鉴权由同一套每车间生效封顶推导；按委派单放开的高密级放行条款不会被预过滤删空，被拒条款也不会进入候选集。委派提权仅作用于被委派车间（含层级下游），不外溢至岗位本职或其它车间。
- 委派可回放不变量：审计报告内嵌 `DelegationSnapshot`；以原 `query_ts` 回放时，后到的吊销/到期不得把当时有效的委派判失效。委派登记簿的每次签发/吊销单调推进 `revision` 并同步清空检索缓存，重算后不再召回受限条款。
- 版本生效不变量：同一 `doc_family` 内在任意 UTC 时点至多存在一份 `EFFECTIVE` 修订版；任何 `RETIRED`/`SUPERSEDED` 条款不得进入活跃检索命中或通过逐句核验。
- 数值校准不变量：`stable_softmax` 在 `±500` 极端输入下总和严格等于 `1.0` 且无 `NaN/Inf`。

## 5. 运行边界与非目标范围

- 当前致密检索通道使用纯标准库 48 维字符三元组哈希投影向量，未接入外部 GPU 稠密向量模型推理服务。
