# SQLite 固定快照

- 快照文件：`state-20261208T105543Z.sqlite3`
- 快照 UTC 时间：`2026-12-08T11:02:31.724222Z`
- 来源：`runtime/harness-workbench/state.sqlite3`
- 备份方式：Python `sqlite3.Connection.backup()`，源库以 `mode=ro` 打开。未直接复制活库文件。
- 说明：本快照是 L1/L5 的固定证据面。活库会随队列持续变化，论文数字均基于此快照，不与项目卡实时队列计数混用。

## 快照计数

- jobs：{"cancelled": 3, "done": 36, "failed": 7, "paused": 6, "queued": 1, "running": 4, "waiting_gpu": 3}
- diagnostics：{"alignment": 1, "dimension": 4, "environment": 12, "execution": 87, "harness_runtime": 2, "human_correction": 33, "interface": 2, "observation": 23, "preprocessing": 2, "progress_stalled": 4, "resource": 6, "score_anomaly": 11}
- leases：12
- `job.heartbeat` events：204019
- diagnostics 总数：187

复核命令：`python3 -c "import sqlite3; c=sqlite3.connect('file:paper/findings/snapshots/state-20261208T105543Z.sqlite3?mode=ro',uri=True); print(c.execute(\"select count(*) from objects where kind='diagnostics'\").fetchone()[0])"`
