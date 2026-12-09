# L0 基座边界

## 主张

EasyTSAD 的原版基座提供 18 个内置方法、五种 TrainingSchema，以及由 `Evaluations` 实现的指标协议。它们属于上游/基座能力，本文的活基准、Harness 和 Verify 工作在其上运行，没有把这些能力计作本文贡献。

## 证据

- 18 个方法清单直接来自仓库 README 的 Built-in Methods 表（`README.md:53-78`）：`AR`, `LSTMADalpha`, `LSTMADbeta`, `AE`, `EncDecAD`, `SRCNN`, `AnomalyTransformer`, `TFAD`, `Donut`, `FCVAE`, `DCDetector`, `MatrixProfile`, `SubLOF`, `SAND`, `SubOCSVM`, `TimesNet`, `OFA`, `FITS`。
- 五个 schema 的导出位置是 `EasyTSAD/TrainingSchema/__init__.py`，类实现分别在 `Naive.py`, `MTS.py`, `AllInOne.py`, `ZeroShot.py`, `ZeroShotCrossDS.py`。
- 指标协议与实现位于 `EasyTSAD/Evaluations/Protocols/` 和 `EasyTSAD/Evaluations/Metrics.py`。README 的 Built-in Evaluation Protocols 表（`README.md:80-111`）列出 point、event、range/VUS 协议。活榜单对外投影的三项指标字段是 `event_f1`, `point_f1`, `auprc`，见 `leaderboard/public/benchmark.json` 任一 `results[]`。
- 仓库历史可核 commit `a6f00e6`（2026-11-06，加入 reproduction harness、LiveLeaderBoard 与榜单）及当前 HEAD `686dc86`。没有在本地证据中核到一个独立的上游 EasyTSAD commit，因此不把上游 commit 号臆写为外部来源。

## 可复核命令

```bash
sed -n '53,111p' README.md
sed -n '1,30p' EasyTSAD/TrainingSchema/__init__.py
find EasyTSAD/Evaluations/Protocols -maxdepth 1 -type f -name '*.py' | sort
python3 - <<'PY'
import json
x=json.load(open('leaderboard/public/benchmark.json'))
print(len(x['methods']), len(x['datasets']), len(x['results']))
PY
git show --oneline --no-patch a6f00e6 686dc86
```

## 边界

已证实的是上述源码、README 和当前发布 JSON 的存在及字段。本文新增的 Harness、Verify、治理与数据画像属于本轮工作范围。未证实的是任何没有本地文件、JSON 字段或可复核 commit 支撑的外部上游版本关系。
