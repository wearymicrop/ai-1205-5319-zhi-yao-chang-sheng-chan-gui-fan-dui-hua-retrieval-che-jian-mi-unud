# 规格契约 · `pharma_gmp_rag`

## 1. 模块依赖 DAG 与公开接口边界

所有跨模块调用均严格经由 `__init__.py`、`contracts.py` 或 `service.py` 暴露，形成单向无环图（DAG）：

1. `qa_turn_resolver` → 无内部业务依赖。输入 `session_id`、`turn_idx`、`utterance` 与 `history`，输出 `ResolvedTurnQuery`（含 `UnicodeSpan` 原文偏移、`EntityAnchor` 与 `query_terms`）。
2. `suite_clearance_acl` → 无内部业务依赖。输入 `SuiteCredential` 与 `at_utc`，输出 `PreFilterSpec`（`allowed_suites`、`max_tier`、`acl_digest`）与 `ClearanceDecision`。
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
| `SECURITY_TIER_INSUFFICIENT` | 操作员密级低于条款要求 |
| `DELEGATION_EXPIRED` | 跨车间临时授权超过截止 UTC 时间 |
| `RETIRED_SOP_BLOCKED` | 检索或引用已作废或被替代 SOP 版本 |
| `INTERVAL_OVERLAP` | 同系列 SOP 生效区间交叉重叠 |
| `CAS_CONFLICT` | `expected_lock_seq` 与存储内版本不一致 |
| `OFFSET_MISMATCH` | 原文 `[char_start, char_end)` 切片与存储条款不符 |
| `UNGROUNDED_CLAIM` | 声明句子与现行条款词项覆盖度低于阈值 |
