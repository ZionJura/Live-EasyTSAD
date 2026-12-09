# Live-EasyTSAD Phase A 交付报告

复核时间为 2026-12-08 10:21 UTC，工作区为 `/home/v-zzr25/workplace/Live-EasyTSAD`，workspaceId 为 `wks_78e6b538cf9cb602`。本轮只在 sp-1 本机读仓库、公开 JSON、Harness SQLite 和本机队列快照，未修改运行中任务、Verify 评分或线上服务。

## 1. A0 模块盘点与部署机制

完整盘点见 [`A0_inventory.md`](A0_inventory.md)。真实命名是 FETCH、Harness 主复现流程、Harness 内置 `DIAGNOSE → IMPLEMENT` 修复环和 Verify。仓库内没有独立 AutoReproduce 或 PaperCoder 目录。

现有交付页实际路径是 `leaderboard/dist/index.html`、`verify/dist/index.html`、`web-directory/static/index.html`。`method/dist/index.html` 与 `dashboard/dist/index.html` 在当前仓库不存在。榜单部署脚本为 `leaderboard/scripts/deploy_webhost.sh`，目标入口为 `http://49.232.30.3/liveadboard/` 与 `https://zr-zhang25.cn/liveadboard/`。既有逐文件哈希和烟测材料在 `leaderboard/artifacts/release-20261208T035816Z/`。

## 2. 卡片数字复核

| 背景卡数字 | 复核结果 | 实际来源 |
|---|---|---|
| revision `20261208T035816Z`、81 方法、12 数据集、789 条结果 | 一致 | `leaderboard/artifacts/release-20261208T035816Z/DELIVERY.md` 与 `leaderboard/public/benchmark.json` |
| HTTP/HTTPS 双入口逐文件哈希与烟测 | 一致，沿用既有 artifact 证据 | `leaderboard/artifacts/release-20261208T035816Z/online-49.232.30.3.sha256`、`online-zr-zhang25.cn.sha256`、`DELIVERY.md` |
| 回滚点 `20261204T080438Z-core-static-layout` | 一致，artifact 中有明确回滚目标 | `leaderboard/artifacts/release-20261208T035816Z/release-rollback-target.txt` |
| sp-1 60 项，36 done/4 running/1 queued/10 failed/6 paused/3 cancelled | 不一致。当前 SQLite 是 60 项，36 done/6 running/4 failed/4 queued/1 waiting_gpu/6 paused/3 cancelled | `runtime/harness-workbench/state.sqlite3`，只读查询 `objects(kind='jobs')` |
| zzr2 160 项，52 done/3 running/4 waiting_gpu/49 failed/40 paused/12 cancelled | 未在本机找到可直接复核的 160 项独立任务文件。现有本机队列快照记录 zzr2 分配 120 项，其中 22 done、1 assigned、97 blocked | `/home/v-zzr25/easytsad-orchestrator/queue/state.json` |
| Verify 78 方法 probe，47/10/21 | 不一致。公开榜单 81 方法的 probe 原因为 47 ok、12 dependency_unavailable、10 timeout、7 method_execution_failed、2 output_contract_failed、3 未审计 | `leaderboard/public/benchmark.json` |
| coreStaticScore 68 项有分，17.25–98.36，中位 49.11 | 不一致。当前侧车有 81 项，全部有数值投影，范围 0–98.36，中位 45.00 | `leaderboard/public/core-static-scores.json` |
| verify-scores 通过 11/失败 3/待复算 45/缺材料 19 | 一致 | `leaderboard/verify-scores.json` |
| ARIMA/CBLOF/KNN 0 分未审计降级 | 部分一致。三方法在榜单 probe 为未审计，coreStaticScore 为 0 且证据为 missing_reference | `leaderboard/public/benchmark.json`、`leaderboard/public/core-static-scores.json` |
| HCFM A800 batch 128，9.13s→4.69s | 未复核。本机可读 HCFM 配置为 `hcfm_batch_size = 256`，运行 manifest 有 `elapsed_s`、host 和 CUDA 字段，但未找到 9.13 与 4.69 两个读数的事实文件 | `EasyTSAD/Methods/HCFM/config.toml`、`EasyTSAD/Methods/HCFM/reproduction/runs/` |

## 3. CSV 交付

导出脚本为 [`export_data.py`](export_data.py)，输出目录为 [`data/`](data/)。四张表及字段说明如下。

| 表 | 文件 | 行数 | 原始来源 |
|---|---|---:|---|
| 统一榜 | `data/benchmark_results.csv` | 789 | `leaderboard/public/benchmark.json` |
| Verify 核验 | `data/verify_audit.csv` | 81 | `leaderboard/public/benchmark.json`、`leaderboard/public/core-static-scores.json`、`leaderboard/verify-scores.json` |
| 双机队列现状 | `data/queue_tasks.csv` | 258 | `/home/v-zzr25/easytsad-orchestrator/queue/state.json` |
| 失败与暂停清单 | `data/queue_failures_paused.csv` | 216 | `data/queue_tasks.csv` 的 blocked/failed/paused/cancelled 子集 |

每张 CSV 都有对应的 `_fields.md`。CSV 使用 UTF-8、首行表头，统一主键字段为 `method_id` 与 `dataset_id`，协议在 `schema` 字段保留。当前队列快照有 111 条未分配项，另有 local 27 与 zzr2 120，故表 3 保留 `machine=unassigned`，没有将未分配项伪装成某台机器的任务。

## 4. HTML 交付

项目介绍与演示页为 [`live-easytsad-project.html`](live-easytsad-project.html)。实习生工作分工骨架为 [`intern-work-division.html`](intern-work-division.html)。两个页面均为单文件、内嵌 CSS、内联 SVG、无外网资源，使用系统字体降级，包含窄屏断点、键盘焦点样式和 `prefers-reduced-motion` 处理。

A2 已复制到 `leaderboard/public/live-easytsad-project.html`，随 Vite 构建后目标路径为 `leaderboard/dist/live-easytsad-project.html`。公网发布 URL 及 smoke 结果在发布命令完成后回填本报告。

## 5. 当前阻塞与缺口

1. 背景卡中的双机任务统计与当前可读快照口径不同。表 3 采用本机能复核的 `/home/v-zzr25/easytsad-orchestrator/queue/state.json`，Harness SQLite 统计单独写入 A0。
2. zzr2 的 160 项独立任务清单未在 sp-1 本机形成可直接读取的任务文件。按全局约束，本轮没有 SSH 访问 zzr2。
3. HCFM 9.13s→4.69s 的原始数据文件未找到，因此页面使用已复核的 HCFM 配置与 manifest 证据，不把该读数写成已验证事实。
4. Phase B 的四个飞书链接暂留 `{{FEISHU_LINK_板块x}}`，未发布实习生分工页。

