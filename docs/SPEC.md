# 规格契约 · `pharma_gmp_rag`

## 1. 模块依赖 DAG 与公开接口边界

所有跨模块调用均严格经由 `__init__.py`、`contracts.py` 或 `service.py` 暴露，形成单向无环图（DAG）：

1. `qa_turn_resolver` → 无内部业务依赖。输入 `session_id`、`turn_idx`、`utterance` 与 `history`，输出 `ResolvedTurnQuery`（含 `UnicodeSpan` 原文偏移、`EntityAnchor` 与 `query_terms`）。
2. `suite_clearance_acl` → 无内部业务依赖。输入 `SuiteCredential` 与 `at_utc`，输出 `PreFilterSpec`（`allowed_suites`、`max_tier`、`effective_tier_by_suite`、`acl_digest`）与 `ClearanceDecision`。`DelegationRegistry` 维护跨车间临时委派单（`DelegationOrder`）与吊销事实（`RevocationRecord`），并在签发/吊销时触发缓存失效回调；`DelegationSnapshot` 固化问询时点的委派/吊销状态供审计回放。
3. `sop_version_chain` → 依赖 `core.gmp_sqlite` 与 `suite_clearance_acl.contracts`。维护 `sop_revisions` 修订链、`[effective_from, retired_at)` 区间校验及 `sop_clauses` 原文偏移索引。
4. `retired_sop_shield` → 依赖 `sop_version_chain.contracts` 与 `sop_version_chain.service`。筛选指定 UTC 时点仍处于 `EFFECTIVE` 且在区间内的条款，并对 `RETIRED` / `SUPERSEDED` 条款生成 `InterceptedCitation`。
5. `batch_doc_retriever` → 依赖 `core.gmp_sqlite`、`qa_turn_resolver.contracts`、`suite_clearance_acl.service`、`sop_version_chain.service`、`retired_sop_shield.service`。输出 `RetrievalBundle`（含 `cache_key`、`hits` 与 `blocked_retired`）。
6. `clause_ground_check` → 依赖 `batch_doc_retriever.contracts`、`retired_sop_shield.contracts`、`qa_turn_resolver.contracts`。逐句校验 `DraftClaim` 对活跃命中条款的蕴含覆盖率与原文偏移一致性。
7. `gmp_evidence_store` → 依赖 `core.gmp_sqlite`、`qa_turn_resolver.service`、`sop_version_chain.service`、`batch_doc_retriever.service`、`clause_ground_check.service`。执行全流程并将 `ComplianceVerificationReport` 写入 `qa_audit_records` 与 `wal_events`。

## 2. 核心算法与数学约束

- **半开 UTC 有效区间**：对于同一 `doc_family` 内任意两份非 `DRAFT` 版本 $A, B$，要求 $[t_{A,\text{start}}, t_{A,\text{end}}) \cap [t_{B,\text{start}}, t_{B,\text{end}}) = \emptyset$。
- **Max-shifted LogSumExp / Softmax**：对任意实数对数几率序列 $z \in [-500, 500]$，计算 $\text{LSE}(z) = m + \ln \sum_i \exp(z_i - m)$（其中 $m = \max_i z_i$），保障概率和为 `1.0` 且无 `NaN/Inf`。
- **加权 RRF 融合**：$\text{RRF}(d) = \frac{w_{\text{lex}}}{k + r_{\text{bm25}}(d)} + \frac{w_{\text{dense}}}{k + r_{\text{cos}}(d)}$，以 `clause_id` 字典序作确定性平局决胜。
- **摘要绑定缓存键**：$\text{key} = \text{SHA256}(\text{code\_version}, \text{acl\_digest}, \text{corpus\_digest}, \text{policy\_digest}, \text{query\_terms}, \text{query\_ts}, k)$。

## 3. 退化原因码

| 原因码 | 触发场景 |
|---|---|
| `CROSS_SUITE_ACL_DENIED` | 跨车间访问未授权生产区 SOP |
| `SECURITY_TIER_INSUFFICIENT` | 操作员密级低于条款要求（按该车间生效封顶裁决） |
| `DELEGATION_EXPIRED` | 跨车间临时授权超过截止 UTC 时间 |
| `DELEGATION_REVOKED` | 跨车间临时委派单已在问询时点（含）之前被吊销 |
| `RETIRED_SOP_BLOCKED` | 检索或引用已作废或被替代 SOP 版本 |
| `INTERVAL_OVERLAP` | 同系列 SOP 生效区间交叉重叠 |
| `CAS_CONFLICT` | `expected_lock_seq` 与存储内版本不一致 |
| `OFFSET_MISMATCH` | 原文 `[char_start, char_end)` 切片与存储条款不符 |
| `UNGROUNDED_CLAIM` | 声明句子与现行条款词项覆盖度低于阈值 |

## 4. 临时委派统一封顶与可回放裁决

- **同一上限裁决**：存储边界前置过滤（`PreFilterSpec.effective_tier_by_suite`）与单条鉴权（`evaluate_clause_access`）由同一套每车间生效封顶推导。放行条款不会在预过滤阶段被删空，被拒条款也不会进入候选集。
- **按委派单放开、按岗位封顶并存**：岗位本职可达车间始终以岗位 `max_tier` 封顶；生效中的跨车间委派单将**被委派车间**（含其层级下游）的封顶放开至委派单 `max_tier`，即使该密级高于岗位；封顶提升不外溢到任何其它车间，杜绝越权扩散。
- **半开窗口 + 吊销时点**：委派仅在 `[granted_at, expires_at)` 且问询 UTC 早于 `revoked_at` 时生效。吊销是带 UTC 时间戳的永久事实。
- **审计快照与原时点回放**：每次取证将 `DelegationSnapshot`（含登记簿 `registry_revision` 与逐条 `active_at_query`/`revoked` 状态）写入审计报告。原 `query_ts` 回放以快照为权威依据，后到的吊销不得把当时有效的委派判失效；前向时点回放则可观察到吊销/到期漂移。
- **吊销即失效**：`DelegationRegistry` 的签发/吊销单调推进 `revision` 并同步触发检索缓存清空回调，重算后不再召回受限条款；`acl_digest` 同时绑定生效封顶与委派状态，提供第二重缓存键失效保护。
