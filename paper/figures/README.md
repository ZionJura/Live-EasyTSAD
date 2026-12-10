# Paper figures

本目录包含面向 NeurIPS/VLDB 排版的五张英文 SVG 图、对应的 Mermaid 可编辑源码，以及 `fig5` 的只读重算脚本。SVG 使用统一的 1600px 画布、深色文字和低饱和分层色，图内文字全部为英文。

## 图注与出处

| 文件 | 中文图注 | 对应论文章节 | 数字与实现出处 |
|---|---|---|---|
| `fig1_system_architecture.svg` | **系统架构。** 五层结构从 EasyTSAD 基座、Agentic Harness 自动化、多层 Verify 核验、版本化发布治理延伸到公开排行榜与 API。图中目录名按仓库实际路径标注。 | System overview / Architecture | 基座目录 `EasyTSAD/Controller/`, `EasyTSAD/DataFactory/`, `EasyTSAD/TrainingSchema/`, `EasyTSAD/Evaluations/`, `EasyTSAD/Methods/`, `EasyTSAD/Exptools/`, `EasyTSAD/Plots/`, `EasyTSAD/Runtime/`；Harness `EasyTSAD/Harness/tsad_harness/`, `EasyTSAD/Harness/tasks/`, `scripts/harness`, `envs/registry.toml`；核验 `verify/`, `scripts/probe_verify.py`；发布 `LiveLeaderBoard/pipeline/`, `LiveLeaderBoard/catalog.toml`, `leaderboard/artifacts/`, `leaderboard/public/`, `leaderboard/dist/`。 |
| `fig2_harness_lifecycle.svg` | **Harness 生命周期。** 任务按 FETCH、RESEARCH、IMPLEMENT、EVALUATE、REPORT、DONE 推进，异常评测进入 DIAGNOSE 并回环到 IMPLEMENT。各阶段旁注结构化产物和运行保障。 | Agentic reproduction / Execution protocol | 状态枚举和迁移 `EasyTSAD/Harness/tsad_harness/task.py`；阶段产物与保障说明 `EasyTSAD/Harness/README.md`；心跳、租约和诊断调度 `EasyTSAD/Harness/tsad_harness/scheduler.py`；运行输出检查 `EasyTSAD/Harness/tsad_harness/runner.py`。 |
| `fig3_verify_pipeline.svg` | **三层核验流程。** Probe 四项检查先筛选入口与输出，Core Static 对结构、训练和损失给出静态证据，Formal Verify 汇总静态和动态证据，并以严格的加权总分门槛决定通过。 | Verification / Audit protocol | Probe 分数 100/50/25/0 的 47/2/17/15 分布取自 `leaderboard/public/benchmark.json` 的 `methods[*].probeVerificationScore`；静态类别 4/64/13 取自 `leaderboard/artifacts/release-20261208T035816Z/release-core-static-scores.json` 的 `methods[*].evidenceStatus`；正式状态 11/3/45/19 与 NSIBF 76.8239、PAI 78.992、TFAD 79.769 取自 `leaderboard/verify-scores.json`；权重 `0.4 × static + 0.6 × dynamic`、严格 `total > 80` 取自 `EasyTSAD/Harness/tsad_harness/verify_formal.py`。 |
| `fig4_living_governance.svg` | **活基准治理闭环。** 运行、核验、版本化发布、HTTP/HTTPS 哈希烟测和回滚形成闭环，双机队列与未审计降级路径作为运行侧约束呈现。 | Living benchmark / Release governance | 发布与回滚实现 `LiveLeaderBoard/pipeline/`, `leaderboard/scripts/deploy_webhost.sh`, `leaderboard/artifacts/`；公开双入口和版本字段 `leaderboard/README.md`, `leaderboard/public/benchmark.json`, `LiveLeaderBoard/results/benchmark.json`；未审计降级方法由 `leaderboard/public/benchmark.json` 的方法字段核对 ARIMA/CBLOF/KNN；重复冲突取消 AE/LOF/OCSVM 来自 2026-12-08 交接事实清单。图中双机仅标出交接清单确认的 `local runner`、`peer-runner` 和 GPU6–7 约束，未绘制未在仓库配置中复核的队列容量。 |
| `fig5_data_assets.svg` | **基准数据资产。** 只读扫描公开 benchmark JSON，展示每个方法覆盖的数据集数量分布和五种协议的结果行计数。 | Benchmark / Data coverage | `leaderboard/public/benchmark.json` 的 `methods`, `datasets`, `results` 字段；脚本 `paper/figures/scripts/recompute_fig5.py` 重新计算 12 数据集、81 方法、789 条结果、覆盖 12/≥9/≤6 为 1/31/50，以及协议 `naive/mts/zero_shot/all_in_one/zero_shot_cross_ds` 为 375/212/102/99/1。 |

## 可编辑源码与重算

- Mermaid 源码分别为 `fig1_system_architecture.mmd`、`fig2_harness_lifecycle.mmd`、`fig3_verify_pipeline.mmd`、`fig4_living_governance.mmd`、`fig5_data_assets.mmd`。
- `scripts/render_figures.py` 使用 Python 标准库生成五张 SVG，并从公开 JSON 计算 fig5 的柱形高度。
- `scripts/recompute_fig5.py` 只读 `leaderboard/public/benchmark.json`，不会写回输入文件或仓库其他目录。

```bash
python3 paper/figures/scripts/recompute_fig5.py
python3 paper/figures/scripts/render_figures.py
```

## 未证实项

- 双机队列容量只在本轮交接事实清单中提供，当前仓库只读扫描未发现其配置路径，因此图 4 不绘制 60/160 容量数字。GPU6–7 约束同样只按交接清单标注。
- 交接清单提到的两条历史 revision 标签 `20261204T080438Z`、`20261208T035816Z` 未在仓库文本中作为同一格式的完整索引出现，图 4 不绘制这些时间戳。当前公开 JSON 的可复核 revision 是 `leaderboard/public/benchmark.json` 的 `revision` 字段。
- 仓库内没有 `orchestrator/` 或 `federated/` 目录，图 1 未绘制这些模块。
