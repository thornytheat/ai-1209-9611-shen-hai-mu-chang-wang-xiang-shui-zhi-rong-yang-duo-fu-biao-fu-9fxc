> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# mariculture-do-mask

深海牧场网箱水质溶氧多浮标融合及零权重滤除引擎（Pure Python 3.11 Standard Library）。

面向深远海智能网箱养殖多浮标溶氧（DO）、盐度（PSU）与海流传感微批特征归约及耗氧速率参数训练，保障漂流失效浮标零权重槽位严格零贡献、跨网箱分片与微批尺寸数值等价，并支持校准规则版本回滚隔离、迟到分片撤回与幂等重放。

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m mariculture_do_mask.cli demo
PYTHONPATH=src python3 -m mariculture_do_mask.cli bench --items 400
PYTHONPATH=src python3 -m mariculture_do_mask.cli fault-replay

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m mariculture_do_mask.cli serve --host 0.0.0.0 --port 8000
```

## 目录结构

- `src/mariculture_do_mask/buoy_probe_intake/`：多浮标批次接入、UTC 时区归一、潮汐窗切片、脱锚填充槽位标记与未来样本截断
- `src/mariculture_do_mask/zero_weight_filter/`：溶氧/盐度/海流缩放、生物附着/零权重/缺失哨兵严格滤除及恒定读数除零保护
- `src/mariculture_do_mask/oxygen_cage_fold/`：跨网箱耗氧通量特征确定性归约与乱序/分片等价折叠
- `src/mariculture_do_mask/tide_grad_stepper/`：耗氧速率梯度累积、极值尺度护栏、范数裁剪与潮汐衰减步进
- `src/mariculture_do_mask/algal_anomaly_gate/`：赤潮藻华突变门控、异常浮标衰减与校准规则陈旧围栏
- `src/mariculture_do_mask/aquaculture_wal/`：SQLite WAL 网箱校准账本、`BEGIN IMMEDIATE` 乐观锁、幂等去重、迟到分片撤回与版本回滚
- `src/mariculture_do_mask/salinity_parity_check/`：单条/微批/合批/乱序/跨分片五态等价对拍与线性内存基准探针
- `src/mariculture_do_mask/coordinator.py`：跨子系统协调编排器
- `src/mariculture_do_mask/http_api.py`：标准库 `ThreadingHTTPServer` 诊断与业务 API 服务
- `src/mariculture_do_mask/cli.py`：命令行入口（`demo` / `bench` / `fault-replay` / `serve`）

## 快速运行

```bash
# 运行全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行主链路演示
PYTHONPATH=src python3 -m mariculture_do_mask.cli demo

# 运行线性内存与吞吐基准
PYTHONPATH=src python3 -m mariculture_do_mask.cli bench --items 2000

# 运行异常拓扑与数值故障回放
PYTHONPATH=src python3 -m mariculture_do_mask.cli fault-replay

# 启动 HTTP API 服务（容器内监听 8000，compose 映射宿主机 18370）
PYTHONPATH=src python3 -m mariculture_do_mask.cli serve --host 0.0.0.0 --port 8000
```

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18370` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18370/healthz
docker compose down --remove-orphans -v
```
