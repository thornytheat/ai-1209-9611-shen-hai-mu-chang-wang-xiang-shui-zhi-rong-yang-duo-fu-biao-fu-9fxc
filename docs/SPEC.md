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
- `ledger_meta(id INTEGER PRIMARY KEY CHECK (id = 1), lock_rev INTEGER NOT NULL, active_version INTEGER NOT NULL)`
- `shard_commits(commit_id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL, cage_id TEXT NOT NULL, shard_id TEXT NOT NULL, window_epoch INTEGER NOT NULL, rule_version INTEGER NOT NULL, status TEXT NOT NULL, payload_json TEXT NOT NULL, fold_digest TEXT NOT NULL, created_utc INTEGER NOT NULL)`
- `model_checkpoints(checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version INTEGER NOT NULL, rule_digest TEXT NOT NULL, lock_rev INTEGER NOT NULL, respiration_rate REAL NOT NULL, salinity_coef REAL NOT NULL, current_coef REAL NOT NULL, momentum_json TEXT NOT NULL, active INTEGER NOT NULL, created_utc INTEGER NOT NULL)`

## 4. HTTP API 端点规范

| 方法 | 路径 | 功能 |
| --- | --- | --- |
| `GET` | `/healthz` | 健康探针，返回数据库模式与当前生效校准版本 |
| `GET` | `/routes` | 返回所有可用 REST 路由清单 |
| `POST` | `/api/v1/cages/ingest` | 接入分片浮标批次并执行滤除、折叠与幂等落账 |
| `POST` | `/api/v1/cages/step` | 基于激活分片执行耗氧速率训练步进与藻华门控 |
| `POST` | `/api/v1/calibration/rollback` | 回滚校准规则版本并隔离陈旧累积态与围栏 |
| `POST` | `/api/v1/cages/retract` | 撤回迟到分片并重建网箱融合基线 |
| `GET` | `/api/v1/cages/state` | 查询当前网箱模型参数、活跃分片与锁修订号 |
