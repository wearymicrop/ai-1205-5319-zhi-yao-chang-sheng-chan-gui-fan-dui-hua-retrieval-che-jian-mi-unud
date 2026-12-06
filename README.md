> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# `pharma_gmp_rag` · 制药厂生产规范对话检索与车间密级修订失效引擎

纯 Python 3.11 标准库实现的 GMP 质量受权人（QP）多轮偏差问询 RAG 核验系统。系统以 SQLite WAL 账本维护 SOP 修订链、车间密级 ACL 矩阵与半开 UTC 生效区间，在检索排序前执行车间权限前置过滤与作废条款拦截，并通过逐句原文字符偏移核验与 WAL 审计回放确保合规报告可追溯。

## 核心架构（7 个物理隔离模块）

1. `qa_turn_resolver`：多轮偏差问询指代消解与原文 Unicode 字符偏移扫描（先定位 `[raw_start, raw_end)` 再做 NFKC 规整）。
2. `suite_clearance_acl`：车间密级矩阵、跨车间临时委派登记簿（签发/吊销/快照）与临时授权时间窗前置过滤（`QA_RELEASE_GLOBAL` / `A_STERILE_FILL` / `B_ASEPTIC_PREP` / `C_SOLID_DOSE` / `D_WAREHOUSE`）。检索预过滤与单条鉴权按同一套每车间生效封顶裁决：岗位本职车间按岗位封顶，生效委派单仅放开被委派车间至委派密级，吊销即时失效并清空检索缓存，审计快照支持原时点回放。
3. `sop_version_chain`：SOP 修订链、`[effective_from, retired_at)` 半开 UTC 区间冲突检测、CAS 乐观锁状态推进及逐句条款切片索引。
4. `retired_sop_shield`：作废/被替代/未生效 SOP 拦截器，并回指当前有效后继版本 `successor_rev_id`。
5. `batch_doc_retriever`：ACL + 时点双前置过滤后的 Okapi BM25 + 48 维字符三元组致密余弦 RRF 融合检索，带 Max-shifted Softmax 校准与摘要绑定缓存。
6. `clause_ground_check`：逐句合规声明核验，校验原文字符切片对齐、词项蕴含重叠度及跨车间/作废引用诊断。
7. `gmp_evidence_store`：全链路合规报告 WAL 落账与跨版历史审计回放对账。

## 快速运行

```bash
# 运行标准端到端演示（多轮偏差问询 + 逐句核验）
PYTHONPATH=src python3 -m pharma_gmp_rag.cli demo

# 运行退化阻断演示（跨车间越权、作废 SOP 引用、CAS 并发冲突、时间窗重叠）
PYTHONPATH=src python3 -m pharma_gmp_rag.cli degraded

# 启动 HTTP 服务（默认端口 8000，Compose 映射至 18419）
PYTHONPATH=src python3 -m pharma_gmp_rag.server --host 0.0.0.0 --port 8000

# 运行全量单元测试（64 个用例）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```
