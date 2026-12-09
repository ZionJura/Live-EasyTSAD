# L5 实证发现

> SQLite 数字均基于固定快照 `paper/findings/snapshots/state-20261208T105543Z.sqlite3`（UTC 2026-12-08T11:02:31.724222Z）。活库持续漂移，不与项目卡实时队列计数混用。

## 失败分类学主表

|类别|代表方法|证据|当前状态|
|---|---|---|---|
|无官方代码/替代来源|DAGMM、EIF、Isolation_Forest、Series2Graph|`EasyTSAD/Harness/tsad_harness/pipeline.py` 的 `ALTERNATIVE_SOURCES` 映射到 sklearn；对应 job/diagnostic 记录 alternative source|代码路径存在，使用受控替代来源，不能称为官方实现复现|
|OOM/资源上限|CANDI、ICDiffAD、MindTS、OFA、TFAD|固定快照 `diagnostics.category=resource` 共 6 条；其中 ICDiffAD 明确记录 12 GiB GPU 首批 OOM，TFAD/OFA AIOPS failed|部分进入 paused/failed，资源结论依赖当前设备|
|环境/依赖|DWT_MLEAD、PCA、CANDI、KAN_AD|固定快照 `environment` 共 12 条；CANDI journal 记录 uv EDQUOT 和 matplotlib 缺失，KAN_AD 记录 NumPy 2 的 `np.Inf` 不兼容|环境可修复性已记录，不能外推算法质量|
|长尾/超时|SARIMA、AutoTSAD、CAD、OFA|`progress_stalled` 共 4 条，SARIMA AIOPS 3600 秒无进展；benchmark probe 对 AutoTSAD/CAD/OFA 为 timeout|超时是运行边界，未证明方法理论不可行|
|租约/调度|KMeans、SubOCSVM|KMeans journal 记录 GPU lease 等待超过 24 小时；固定快照有 204019 `job.heartbeat` 事件及 12 条 lease|属于调度与资源竞争案例|
|数据退化/分数异常|CBLOF-Yahoo、KNN-UCR、HBOS/PRISM/IDK_TS-Yahoo|CBLOF job failed；KNN UCR diagnostic 同时标记 constant/all_zero；HBOS、PRISM、IDK_TS Yahoo 标记 constant|部分是成功运行后的待审异常，未据此修改方法|
|执行/接口失败|FITS、ICDiffAD、SAND、telemanom、LSTMADalpha/beta|benchmark probe reason 分别为 method_execution_failed 或 output_contract_failed|通过 Verify 分层拦截，避免进入正式榜单分数|

固定快照共有 187 diagnostics：execution 87、human_correction 33、observation 23、environment 12、score_anomaly 11、resource 6、progress_stalled 4、dimension 4、preprocessing 2、interface 2、harness_runtime 2、alignment 1。

## 可直接写入论文的发现候选

1. **可复现性瓶颈首先出现在运行和证据链。** 60 个 job 中 36 个 done、7 failed、6 paused、4 running、3 cancelled、1 queued、3 waiting_gpu。failed 与 paused 合计 13/60，说明“榜单可见”与“可复现完成”是两个不同状态。边界是这些状态来自当前 harness 快照，不代表历史所有任务。
2. **分层核验能在正式榜单前拦截多类失败。** 81 方法的 probe 分布为 47 ok、12 dependency_unavailable、10 timeout、7 method_execution_failed、2 output_contract_failed、3 未审计。正式 verify 仅 11 个 passed，NSIBF/PAI/TFAD 的复核分数分别为 76.8239、78.992、79.769 并保持 failed。边界是 probe 只覆盖一个代表数据集/schema。
3. **静态证据覆盖显著不均衡。** core static sidecar 中 7/81 方法达到 80 分以上，13/81 为 missing_reference。其余方法虽可有源码或实验 AST 分数，但不能与完整 formal evidence 等同。边界是该评分体系是项目审计分，不是模型性能指标。
4. **数据覆盖长尾明显。** 789 条结果分布在 81 方法和 12 数据集，HYDRA 唯一覆盖 12 个数据集，31 个方法至少 9 条，50 个不超过 6 条。边界是覆盖条数受协议组合和运行状态影响，不能直接作为效果排名。
5. **运行时资源与环境问题会形成方法级长尾。** 固定快照中 execution+environment+resource+progress_stalled 共 109 条（87+12+6+4，类别互斥的求和口径），代表案例包括 12 GiB OOM、NumPy API 断裂、GPU lease 超时和长时间无进展。边界是分类按诊断记录计数，单个 job 可贡献多条诊断。

## 报告偏差分析

当前数据足以计算状态、probe/static 分布和覆盖长尾，但不足以严谨计算“报告偏差对排名的影响”。缺少同一方法在统一数据集、统一协议、统一随机种子下的完整失败前后 paired score，以及被拦截结果的可比分数矩阵。`benchmark.json` 只保留已发布结果，failed/paused/timeout 的完整候选分数未形成可配对表，因此不对排名变化作因果估计。

## 可复核命令

```bash
python3 - <<'PY'
import sqlite3,json,collections
c=sqlite3.connect('file:paper/findings/snapshots/state-20261208T105543Z.sqlite3?mode=ro',uri=True)
for k in ('jobs','diagnostics'):
 rows=[json.loads(b) for _,b in c.execute('select id,body from objects where kind=?',(k,))]
 f='status' if k=='jobs' else 'category'; print(k,collections.Counter(x.get(f) for x in rows))
PY
python3 paper/findings/scripts/recompute_benchmark.py
```
