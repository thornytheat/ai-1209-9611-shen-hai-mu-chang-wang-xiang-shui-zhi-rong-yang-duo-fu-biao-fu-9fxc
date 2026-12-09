# 系统架构与模块设计

## 1. 设计目标

深海网箱传感阵列在台风流场、生物附着及浮标漂移工况下，常出现有效浮标数量动态变化、脱锚空槽位填充、大基准盐度偏移以及跨网箱分片乱序到达等问题。系统在纯 Python 3.11 标准库下构建确定性微批归约与耗氧速率训练流水线，围绕以下四项核心不变量展开：

1. **无效槽位严格零贡献**：`weight <= 0`、脱锚填充标记、生物附着失效标记及缺失哨兵读数不参与样本计数、加权均值、居中方差及通量梯度累积。
2. **多拓扑数值等价**：逐条提交、微批切分、整批合批、样本乱序重排与跨网箱分片归并保持输出特征与更新参数严格一致。
3. **极端数值稳健性**：在大常量偏移与极小扰动、全零权重退化批次、全恒定零方差特征及极端指数级评分场景下不产生 `NaN`/`Inf` 或溢出异常。
4. **事务可追溯与版本隔离**：基于 SQLite WAL 账本维护校准规则版本号与规则摘要，发生版本回滚或迟到分片撤回时，自动隔离并清空绑定旧版本的中间累积态与异常围栏缓存。

## 2. 有向无环依赖图（DAG）

各业务子包严格通过公开契约文件（`__init__.py`、`contracts.py`、`service.py`）交互，依赖方向自底向上无环：

- `buoy_probe_intake`（无内部模块依赖）：负责采样时刻统一换算为 UTC 秒级潮汐桶索引，拦截超过当前潮汐窗截止线（`window_end_utc`）的未来采样，并将脱锚补齐槽位标记为非激活状态。
- `aquaculture_wal`（无内部模块依赖）：封装 SQLite WAL 持久化，提供校准规则版本表、分片提交记录、幂等键去重、`BEGIN IMMEDIATE` 乐观锁校验、迟到分片撤回及版本回滚状态机。
- `zero_weight_filter`（依赖 `buoy_probe_intake.contracts`、`aquaculture_wal.contracts`）：执行溶氧/盐度/海流物理量纲缩放，应用多因子有效性掩码，并在居中增量统计中隔离大偏移抵消与全恒定零方差除零风险。
- `oxygen_cage_fold`（依赖 `buoy_probe_intake.contracts`、`zero_weight_filter.contracts`）：按规范键 `(cage_id, observed_utc, buoy_id, seq_no)` 重排有效观测，采用高精度定点补偿累加与分片归约算子消除浮点加和顺序误差。
- `tide_grad_stepper`（依赖 `zero_weight_filter.contracts`、`oxygen_cage_fold.contracts`、`aquaculture_wal.contracts`）：计算网箱耗氧速率损失与梯度，校验当前校准规则版本与摘要是否匹配，执行安全范数裁剪与潮汐衰减更新；版本不一致时拒绝复用旧累积动量。
- `algal_anomaly_gate`（依赖 `oxygen_cage_fold.contracts`、`tide_grad_stepper.contracts`、`aquaculture_wal.contracts`）：结合局部极值平移的对数指数风险函数评估赤潮藻华冲击得分，对高风险但未失真长尾浮标实施温和衰减，并在校准规则切换时重置陈旧阈值围栏。
- `salinity_parity_check`（依赖上述六个业务子包的公开 `service` 接口）：构建五态拓扑对拍验证与 `tracemalloc` 线性内存压测。

## 3. 版本回滚与撤回联动机制

当调度层触发 `rollback_calibration` 或 `retract_shard` 时，`aquaculture_wal` 在单一 `BEGIN IMMEDIATE` 事务内递增 `lock_rev` 与 `calibration_version` 并生成新的 `rule_digest`。`tide_grad_stepper` 与 `algal_anomaly_gate` 在每次步进与门控前强制核对快照版本与摘要，一旦检测到版本回退或规则变更，立即隔离失效的累积梯度与围栏历史，随后由 `coordinator` 仅基于当前仍在账本中处于激活态的分片重放折叠归约，确保撤回分片与旧规则残留态零泄漏。
