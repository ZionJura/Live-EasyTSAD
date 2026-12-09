# Findings 索引

本目录记录 L0–L5 的可复核案例。所有新增文件仅位于 `paper/findings/`。L1/L5 的 SQLite 数字统一来自固定快照 `snapshots/state-20261208T105543Z.sqlite3`，活库持续漂移，不与实时队列计数混用。

- [L0 基座边界](L0-base-boundary.md)：README、TrainingSchema、Evaluations 与 18 方法清单。
- [L1 Harness 案例](L1-harness-cases.md)：生命周期、uv 隔离、心跳/lease、空结果、分数防伪、SHA-256。
- [L2 Verify 案例](L2-verify-cases.md)：probe 全分布、static 全表、正式 verify 计算复核。
- [L3 活基准治理](L3-living-governance.md)：revision 时间线、回滚目标、降级、双入口哈希烟测。
- [L4 数据资产](L4-data-assets.md)：benchmark.json 的完整数字画像与重算脚本。
- [L5 实证发现](L5-empirical-findings.md)：失败分类学、论文发现候选、报告偏差数据缺口。

## 证据路径汇总

- 基座：`README.md`、`EasyTSAD/TrainingSchema/`、`EasyTSAD/Evaluations/`。
- Harness：`EasyTSAD/Harness/tsad_harness/`、`EasyTSAD/Harness/tasks/*/journal.jsonl`、`runtime/harness-workbench/state.sqlite3`。
- Verify：`leaderboard/public/benchmark.json`、`leaderboard/public/core-static-scores.json`、`leaderboard/verify-scores.json`、`leaderboard/static-scores.json`、`leaderboard/artifacts/probe-verify-*`。
- 治理：`leaderboard/artifacts/release-20261208T035816Z/`、`leaderboard/artifacts/core-static-layout-20261204TSqjVed/`。
- 数据页：`leaderboard/dist/index.html`、`verify/dist/index.html`、`web-directory/static/index.html`。

## 未证实项

- 未在本地证据中核到独立外部上游 commit，L0 只报告仓库内可核 commit。
- 未重新访问线上 HTTP/HTTPS，也未触碰运行服务，因此线上状态依赖已保存 readback 哈希。
- 没有被拦截方法的统一 paired score 矩阵，无法给出报告偏差对排名的因果数值。
- constant/all_zero 诊断有成功运行但待审的实例，不能直接判定为实现错误。
- 12 GiB OOM、lease 超时和依赖失败是当前设备/环境边界，不能外推到所有硬件或环境。

## 复核入口

```bash
python3 paper/findings/scripts/recompute_benchmark.py
python3 -m py_compile paper/findings/scripts/recompute_benchmark.py
```
