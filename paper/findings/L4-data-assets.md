# L4 证据呈现与数据资产

## 重算画像

只读脚本 `paper/findings/scripts/recompute_benchmark.py` 从 `leaderboard/public/benchmark.json` 重新计算：81 方法、12 数据集、789 条结果。协议分布为 `naive=375`、`mts=212`、`zero_shot=102`、`all_in_one=99`、`zero_shot_cross_ds=1`。结果指标字段为 `event_f1`、`point_f1`、`auprc`。

12 个数据集是 AIOPS、MSL、NAB、PSM、PSM-ffill-v1、SMAP、SMD、SWaT、TODS、UCR、WSD、Yahoo。

按每个方法在 `results[].dataset` 上的去重覆盖统计，HYDRA 覆盖 12 个数据集，31 个方法覆盖至少 9 个数据集，50 个方法覆盖不超过 6 个数据集。脚本同时输出完整 coverage histogram，避免把“数据集覆盖”和“结果条数”混淆。

三个 HTML 交付页的本地入口分别是 `leaderboard/dist/index.html`、`verify/dist/index.html`、`web-directory/static/index.html`。榜单页面通过 `leaderboard/public/benchmark.json` API 结构读取 methods/datasets/results/revision 字段，导出逻辑在 `leaderboard/src/data.ts` 与 `leaderboard/src/App.tsx`。

## 可复核命令

```bash
python3 paper/findings/scripts/recompute_benchmark.py
find leaderboard/dist verify/dist web-directory/static -maxdepth 1 -type f -name '*.html' -print
rg -n 'benchmark.json|methods|datasets|results|revision' leaderboard/src leaderboard/index.html
```

## 边界

上述数字全部由当前 JSON 重算。覆盖次数是结果记录覆盖，不等价于方法在每个数据集上都完成了同一训练协议。HTML 文件存在和引用 API 字段已核对，未在本轮启动前端服务。
