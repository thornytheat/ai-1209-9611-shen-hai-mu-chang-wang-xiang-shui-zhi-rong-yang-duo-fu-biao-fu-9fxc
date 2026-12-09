# 数据契约与接口规范

## 1. 浮标观测输入契约（`BuoyReadingInput`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `cage_id` | `str` | 网箱编号（如 `CAGE-01`） |
| `buoy_id` | `str` | 浮标编号（填充槽位可为空或占位符） |
| `observed_at` | `str` | ISO-8601 时间戳（支持 `Z`、`+08:00` 等任意偏移） |
| `seq_no` | `int` | 浮标单调序列号 |
| `dissolved_oxygen` | `float \| None` | 溶氧量（mg/L），缺失哨兵如 `-999.0` 视为无效 |
| `salinity` | `float \| None` | 盐度（PSU） |
| `current_speed` | `float \| None` | 海流速度（m/s） |
| `weight` | `float` | 融合权重，`<= 0.0` 时严格零贡献 |
| `moored` | `bool` | 是否锚定有效，`False` 表示脱锚/填充槽位 |
| `biofouled` | `bool` | 是否发生生物附着失效，`True` 时强制屏蔽 |

## 2. 校准规则版本契约（`CalibrationRuleSet`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `version` | `int` | 单调递增或回滚后分配的新生效版本号 |
| `rule_digest` | `str` | 规则参数 SHA-256 前 16 位摘要 |
| `do_floor_mg_l` | `float` | 溶氧有效下界 |
| `do_ceiling_mg_l` | `float` | 溶氧有效上界 |
| `salinity_ref_psu` | `float` | 盐度参考基准 |
| `current_ref_mps` | `float` | 海流参考基准 |
| `variance_eps` | `float` | 方差除零保护下限 |
| `learning_rate` | `float` | 耗氧速率更新步长 |
| `tidal_decay` | `float` | 潮汐动量衰减因子 |
| `max_grad_norm` | `float` | 梯度范数裁剪上限 |
| `bloom_gate_threshold` | `float` | 藻华突变门控阈值 |
| `bloom_attenuation` | `float` | 异常浮标权重衰减系数 |

## 3. SQLite WAL 持久化表结构

- `calibration_rules(version INTEGER PRIMARY KEY, rule_digest TEXT, params_json TEXT, active INTEGER, created_utc INTEGER)`
- `ledger_meta(id INTEGER PRIMARY KEY CHECK (id = 1), lock_rev INTEGER NOT NULL, fence_epoch INTEGER NOT NULL, active_version INTEGER NOT NULL)`
- `shard_commits(commit_id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL, cage_id TEXT NOT NULL, shard_id TEXT NOT NULL, window_epoch INTEGER NOT NULL, rule_version INTEGER NOT NULL, status TEXT NOT NULL, payload_json TEXT NOT NULL, fold_digest TEXT NOT NULL, created_utc INTEGER NOT NULL, shard_revision INTEGER NOT NULL DEFAULT 1, shard_key TEXT NOT NULL DEFAULT '', effective INTEGER NOT NULL DEFAULT 1, source TEXT NOT NULL DEFAULT 'INGEST', supersedes_commit_id TEXT)`；`status` 取值 `ACTIVE` / `SUPERSEDED` / `RETRACTED`，历史版本只追加不删除。
- `shard_heads(shard_key TEXT PRIMARY KEY, cage_id TEXT, shard_id TEXT, head_commit_id TEXT, revision INTEGER, status TEXT, operation TEXT, lock_rev INTEGER, updated_utc INTEGER)`：每个 `(cage_id, shard_id)` 分片身份只保留一个有效头，补录以新版本替换旧头（旧行转 `SUPERSEDED`），撤回仅把当前头转 `RETRACTED`。
- `cage_caliber(cage_id TEXT PRIMARY KEY, cage_revision INTEGER NOT NULL, rule_version INTEGER NOT NULL, rule_digest TEXT NOT NULL, fence_epoch INTEGER NOT NULL, effective_digest TEXT, updated_utc INTEGER)`：每网箱单调有效修订号与当前规则绑定。
- `region_caliber(id INTEGER PRIMARY KEY CHECK (id = 1), region_revision INTEGER, rule_version INTEGER, rule_digest TEXT, fence_epoch INTEGER, caliber_digest TEXT, updated_utc INTEGER)`：全区口径版本；任何跨网箱分片事件或规则版本变更都递增。
- `reconcile_runs(reconcile_seq INTEGER PRIMARY KEY AUTOINCREMENT, operation TEXT, scope TEXT, affected_cages_json TEXT, shard_key TEXT, shard_id TEXT, idempotency_key TEXT, region_revision INTEGER, cage_revisions_json TEXT, rule_version INTEGER, fence_epoch INTEGER, applied INTEGER, detail_json TEXT, created_utc INTEGER)`：版本化对账台账（`INGEST` / `BACKFILL` / `RETRACT` / `RECONCILE` / `RULE_VERSION` / `RULE_ROLLBACK`）。
- `model_checkpoints(checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version INTEGER NOT NULL, rule_digest TEXT NOT NULL, fence_epoch INTEGER NOT NULL, lock_rev INTEGER NOT NULL, respiration_rate REAL NOT NULL, salinity_coef REAL NOT NULL, current_coef REAL NOT NULL, momentum_json TEXT NOT NULL, active INTEGER NOT NULL, created_utc INTEGER NOT NULL)`

## 3.1 有效分片口径与生效边界

- **有效集合**：区域/网箱折叠只读取 `shard_heads` 中 `status='ACTIVE'` 的头记录（以及未经头表迁移的旧版 `ACTIVE` 行），且载荷的 `(rule_version, rule_digest, fence_epoch)` 必须与当前生效规则三元组一致；旧规则口径分片只留历史，不进入当前折叠与预警。
- **边界判定**：单次撤补只触及一个 `cage_id` 的载荷且规则未变 → `scope=CAGE`，仅递增该网箱 `cage_revision` 并重建该网箱权重/预警，其他网箱缓存视图按修订号命中、继续可用；分片载荷触及 ≥2 个网箱、显式区域对账或校准规则发布/回滚 → `scope=REGION`，递增 `region_revision` 并隔离全区旧口径。
- **并发与幂等**：所有撤补状态迁移在单一 `BEGIN IMMEDIATE` 事务 + 进程写锁内完成；补录以 `idempotency_key` 去重，同一密钥重试返回原结果（`deduplicated=true`）且只产生一份贡献；同一 `(cage_id, shard_id)` 任意时刻至多一个有效头。显式 `expected_lock_rev` 不匹配返回 `409 optimistic_lock_conflict`；缺省则在事务内读取当前修订串行化。
- **追平 SLA**：1000 条读数流式追平（小批 intake/filter/fold + 增量合并，不保留逐分片折叠）耗时 ≤ 2.0 s，`tracemalloc` 峰值 ≤ 4 MiB（`POST /api/v1/reconcile/catch-up` 与 `cli catch-up` 输出 `passed` 布尔）。

## 4. HTTP API 端点规范

| 方法 | 路径 | 功能 |
| --- | --- | --- |
| `GET` | `/healthz` | 健康探针，返回数据库模式、当前生效校准版本与区域口径修订号 |
| `GET` | `/routes` | 返回所有可用 REST 路由清单 |
| `POST` | `/api/v1/cages/ingest` | 接入分片浮标批次并执行滤除、折叠与幂等落账（头感知版本链） |
| `POST` | `/api/v1/cages/backfill` | 补录迟到分片：同分片身份仅保留一份有效贡献，同幂等键重试只生效一次，返回边界与刷新后的有效口径 |
| `POST` | `/api/v1/cages/step` | 基于激活分片执行耗氧速率训练步进与藻华门控 |
| `POST` | `/api/v1/calibration/rollback` | 回滚校准规则版本并隔离陈旧累积态与围栏（REGION 边界） |
| `POST` | `/api/v1/cages/retract` | 撤回迟到分片，原子迁移有效头并重建耗氧权重、藻华预警与台账口径 |
| `GET` | `/api/v1/cages/state` | 查询当前网箱模型参数、活跃分片、锁修订号、有效口径快照与对账运行记录 |
| `GET` | `/api/v1/cages/effective?cage_id=...` | 查询单个网箱（缺省为全区）的有效折叠权重与藻华预警视图 |
| `POST` | `/api/v1/reconcile/run` | 按有效分片重放权重/预警并写入 `RECONCILE` 对账记录，返回生效边界 |
| `POST` | `/api/v1/reconcile/catch-up` | 运行 1000 条读数追平探针，返回耗时、 traced 峰值内存与 SLA 判定 |
