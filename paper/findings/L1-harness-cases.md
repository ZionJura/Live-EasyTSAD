# L1 自动化复现 Harness 案例集

> SQLite 数字均基于固定快照 `paper/findings/snapshots/state-20261208T105543Z.sqlite3`（UTC 2026-12-08T11:02:31.724222Z）。活库会持续漂移，本文不与项目卡实时队列计数混用。

生命周期由 `EasyTSAD/Harness/tsad_harness/pipeline.py` 与 scheduler 驱动，阶段序列为 `FETCH → RESEARCH → IMPLEMENT → EVALUATE → REPORT → DONE`，失败时进入 `DIAGNOSE → IMPLEMENT` 修复环。以下每条都给出主张、证据、命令和边界。

|机制/主张|真实触发实例与证据|可复核命令|边界|
|---|---|---|---|
|生命周期与修复环真实运行|固定快照 `objects(kind='jobs')` 计数为 done 36、failed 7、paused 6、running 4、cancelled 3、queued 1、waiting_gpu 3，共 60。快照 diagnostics 为 187 条，类别含 execution 87 与 human_correction 33。|`python3 - <<'PY'` 查询 `objects` 的 `status` 和 `diagnostics.category` 计数（见 README）。|证明控制器持久化了这些状态，不等于每个 job 的全部阶段都成功。|
|uv 环境隔离|README 的 Environment Management 明确每组方法有独立 uv environment，`envs/registry.toml` 绑定方法。真实 CANDI 诊断记录了 method-local venv 的依赖安装失败和 `matplotlib` 缺包，见 `EasyTSAD/Harness/tasks/CANDI/journal.jsonl` 与 SQLite diagnostic。|`sed -n '130,210p' README.md; rg -n 'UV installation failed|method_CANDI|matplotlib' EasyTSAD/Harness/tasks/CANDI/journal.jsonl`|安装失败是环境实例，不能推导所有方法环境均失败。|
|心跳/lease 防并发冲突|固定快照有 `leases` 表、12 条 lease，事件类型含 `job.heartbeat` 204019 次。scheduler 以 `store.acquire/release` 管理资源。|`python3` 只读查询 `select count(*) from leases` 与 `select type,count(*) from events group by type`；`rg -n 'job.heartbeat|store.acquire|store.release' EasyTSAD/Harness/tsad_harness/scheduler.py`|事件计数反映持久化活动，不能单独证明每次 lease 都正常释放。|
|空结果保护|`runner.py` 的 score loader 明确拒绝 empty、非 1-D、非 finite 数组。SQLite 记录 IMDiffusion 的空/非 finite score 诊断，证据指向 `EasyTSAD/Methods/IMDiffusion/reproduction/runs/attempt_da34d615eff1427b/naive/NAB/manifest.json` 与 `BaseSchema._save_score`。|`sed -n '300,370p' EasyTSAD/Harness/tsad_harness/runner.py; rg -n 'empty or nonfinite|np.empty\(0\)' EasyTSAD/Harness/tsad_harness EasyTSAD/Harness/tasks`|IMDiffusion 的具体失败是已记录实例，不代表所有空数组都会到同一路径。|
|分数防伪检查|代码检查 `nonfinite`, `empty`, `wrongshape`, `constant`, `all_zero`, `core_f1_zero`。真实记录包括 HBOS/PRISM/IDK_TS Yahoo constant、KNN UCR all_zero，以及 IMDiffusion empty/nonfinite。|`rg -n 'nonfinite|wrongshape|constant|all_zero|core_f1_zero' EasyTSAD/Harness/tsad_harness/pipeline.py EasyTSAD/Harness/tsad_harness/runner.py; python3` 查询 diagnostics。|constant/all_zero 诊断有些是“成功但异常待审”，不能直接当作方法 bug。|
|SHA-256 溯源|公开结果的哈希覆盖率为 `source_sha256` 669/789、`git_commit` 530/789、`git_dirty` 530/789、`manifest` 789/789。Verify 案例 NSIBF、PAI、TFAD 在 `leaderboard/verify-scores.json` 中实际记录 `candidate_source_sha256`、reproduction.static、reproduction.dynamic 与 status。|`python3 - <<'PY'` 打印三方法的 `candidate_source_sha256` 与 `reproduction` 字段。|哈希证明绑定和完整性，不能证明算法科学有效。|

### 典型修复实例

- **CANDI**：MSL 实际数组 `[58317,55]`，配置仍是 SWaT 的 `n_vars=51`，上游 MLP 在 `modeling_mlp.py:25` 的 shape assertion 失败。证据为 `EasyTSAD/Methods/CANDI/reproduction/runs/attempt_9ce7b5c0c2b74711/mts/MSL/manifest.json` 与 SQLite `dimension` diagnostic。该事实支持维度错配判断，不支持把它概括为 CANDI 算法错误。
- **ICDiffAD/OFA/TFAD**：SQLite `resource` diagnostics 分别记录 12 GiB GPU 上 OOM、AIOPS failed。它们是资源边界案例，不能由此推断方法在更大显存上必然通过。
- **KMeans**：`EasyTSAD/Harness/tasks/KMeans/journal.jsonl` 记录 GPU lease 等待超过 24 小时并进入 terminal failure，展示 lease/超时路径。

## 可复核命令

```bash
python3 - <<'PY'
import sqlite3,json,collections
c=sqlite3.connect('file:paper/findings/snapshots/state-20261208T105543Z.sqlite3?mode=ro',uri=True)
for kind in ('jobs','diagnostics'):
 rows=[json.loads(b) for _,b in c.execute('select id,body from objects where kind=?',(kind,))]
 key='status' if kind=='jobs' else 'category'
 print(kind, collections.Counter(x.get(key) for x in rows))
PY
```
