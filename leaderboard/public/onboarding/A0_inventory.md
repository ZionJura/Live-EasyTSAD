# Phase A A0 仓库盘点与部署机制

复核时间为 2026-12-08 UTC，目标工作区是 `/home/v-zzr25/workplace/Live-EasyTSAD`。当前 Git 分支为 `main`，工作树已有大量未提交改动。本轮新增文件集中在 `phaseA/`，不写入生产队列、Verify 分数或线上服务。

## 四个模块的真实边界

| 模块 | 真实路径 | 职责 | 主要输入 | 主要输出 |
|---|---|---|---|---|
| FETCH | `EasyTSAD/Harness/tsad_harness/papers.py`、`EasyTSAD/Harness/tsad_harness/pipeline.py`、`EasyTSAD/Harness/prompts/fetch.md`、`EasyTSAD/Methods/<Method>/paper/` 与 `upstream/` | 获取论文材料，识别论文与官方实现，记录来源与 commit | 论文 URL、代码 URL、方法任务 | `paper/meta.json`、`paper/paper.pdf`、`paper/paper.md`、`reproduction/source.json`、`upstream/` |
| 主复现模块 | `EasyTSAD/Harness/tsad_harness/scheduler.py`、`pipeline.py`、`runner.py`、`environments.py`、`report.py`，入口为 `scripts/harness` | 驱动从 FETCH 到 REPORT 的完整复现流程，管理环境、资源租约、恢复与结果落库 | 方法目录、研究产物、`config.toml`、数据集与 schema | `Methods/<Method>/reproduction/runs/`、`Results/Scores/`、`Results/Evals/`、`Results/RunTime/`、`LiveLeaderBoard/results/benchmark.json` |
| 修复模块 | Harness 内的 `DIAGNOSE → IMPLEMENT` 分支，具体代码在 `scheduler.py`、`workers.py`、`worker_tools.py`、`prompts/repair.md`，修复写入 `EasyTSAD/Methods/<Method>/` | 依据执行、维度、对齐、预处理和接口证据安排受控修复与重试 | 失败日志、manifest、诊断记录、方法目录 | `diagnostics.jsonl`、方法适配器、`align.py`、环境声明和下一轮运行记录 |
| Verify | `verify/`、`scripts/probe_verify.py`、`EasyTSAD/Harness/tsad_harness/verify*.py`、`leaderboard/public/core-static-scores.json`、`leaderboard/verify-scores.json` | 运行 probe，审计静态证据，绑定动态结果与 SHA-256，投影四级核验状态 | benchmark JSON、源码、manifest、正式验证材料 | probe 字段、`coreStaticScore`、`verify-scores.json` 与发布侧证据 |

仓库没有名为 AutoReproduce 或 PaperCoder 的独立目录。修复能力由 Harness 的诊断与实现分支承担，代码与提示词均在上表路径内。

## 模块间数据流

```text
论文/代码链接
  → FETCH 写入 paper/、upstream/、reproduction/source.json
  → RESEARCH 产出 config.toml、hyperparameters.json、adapter.yaml、environment/
  → IMPLEMENT 生成 BaseMethod 适配与必要的 align.py
  → EVALUATE 使用 method-local UV 环境训练、打分、写 Results 与 manifest
  → REPORT 生成 benchmark.json 与证据哈希
  → Verify 读取 probe、静态证据、动态 manifest 与哈希
  → 发布导出 leaderboard/public、leaderboard/dist 与回滚 artifact
```

主流程和修复流程的源码证据如下。

```bash
sed -n '1,260p' EasyTSAD/Harness/DESIGN.md
sed -n '35,115p' EasyTSAD/Harness/README.md
sed -n '1,240p' EasyTSAD/Harness/tsad_harness/papers.py
rg -n 'DIAGNOSE|IMPLEMENT|FETCH|EVALUATE|REPORT' EasyTSAD/Harness/tsad_harness
```

## 三个现有交付页与视觉系统

当前工作树实际存在的三个入口是 `leaderboard/dist/index.html`、`verify/dist/index.html` 和 `web-directory/static/index.html`。用户卡中提到的 `method/dist/index.html` 与 `dashboard/dist/index.html` 在本仓库没有对应路径。

`verify/src/index.html` 使用白底、深墨色正文、灰蓝边框、蓝色主色、淡蓝面板、顶部强调线和圆角卡片。`leaderboard/src/styles.css` 进一步使用海军蓝 `#19375c`、蓝色 `#3467ab`、金色 `#b48a38`、淡蓝背景和左侧导航。新页面沿用这套蓝色、金色、白底、细边框、圆角和等宽代码字体组合。

可复核命令如下。

```bash
rg -n 'color-scheme|--accent|--navy|--blue|--gold|border-radius|focus-visible' verify/src/index.html leaderboard/src/styles.css web-directory/static/styles.css
```

## 静态发布与哈希烟测

榜单前端是 React、TypeScript 和 Vite，构建目录为 `leaderboard/dist/`。发布脚本 `leaderboard/scripts/deploy_webhost.sh` 通过现有 SSH 别名 `webhost` 上传新 release 到 `/var/www/liveadboard/releases/<UTC 时间戳>/`，切换 `/var/www/liveadboard/current`，重载 Nginx，并逐入口比较本地与线上 HTML。路径配置由 `leaderboard/deploy/liveadboard-route.nginx.conf` 提供，HTTP 入口为 `http://49.232.30.3/liveadboard/`，HTTPS 入口为 `https://zr-zhang25.cn/liveadboard/`。

发布与回滚命令来自脚本和既有 artifact。

```bash
cd leaderboard
npm run build
bash leaderboard/scripts/deploy_webhost.sh --skip-build
sha256sum dist/index.html dist/benchmark.json dist/core-static-scores.json
curl --fail --location http://49.232.30.3/liveadboard/ -o /tmp/liveadboard-http.html
curl --fail --location https://zr-zhang25.cn/liveadboard/ -o /tmp/liveadboard-https.html
cmp dist/index.html /tmp/liveadboard-http.html
cmp dist/index.html /tmp/liveadboard-https.html
```

当前版本的既有双入口证据保存在 `leaderboard/artifacts/release-20261208T035816Z/online-49.232.30.3.sha256`、`online-zr-zhang25.cn.sha256`、`dist.sha256` 和 `DELIVERY.md`。本轮未触碰线上服务。A2 的新页面发布后会追加同样的 HTTP/HTTPS 状态码、逐文件哈希和 smoke 结果。

## 数字复核

| 指标 | 复核结果 | 数据文件 |
|---|---:|---|
| 方法数 | 81 | `leaderboard/public/benchmark.json` 的 `methods` |
| 数据集数 | 12 | `leaderboard/public/benchmark.json` 的 `datasets` |
| 去重结果数 | 789 | `leaderboard/public/benchmark.json` 的 `results` |
| revision | `41fd6efd9810396211f6df28dc64ac476ff1452be78137e3367ae39392b78572` | `leaderboard/public/benchmark.json` |
| probe | 47 ok、12 dependency_unavailable、10 timeout、7 method_execution_failed、2 output_contract_failed、3 未审计 | `leaderboard/public/benchmark.json` 的 `methods[].probeVerification` |
| coreStaticScore | 81 项，范围 0–98.36，中位数 45.00，7 项不低于 80 | `leaderboard/public/core-static-scores.json` |
| verify-scores | 通过 11、失败 3、待复算 45、缺材料 19 | `leaderboard/verify-scores.json` 的 `methods[].reproduction.status` |
| sp-1 Harness SQLite | 60 jobs，36 done、6 running、6 paused、4 failed、4 queued、1 waiting_gpu、3 cancelled | `runtime/harness-workbench/state.sqlite3` 的 `objects(kind='jobs')` |
| 本机队列分配 | local 27、zzr2 120、未分配 111，共 258 条 | `/home/v-zzr25/easytsad-orchestrator/queue/state.json` |

背景卡给出的双机 60+160 任务和本地实际可读快照不一致。报告、CSV 和页面采用上述文件中的当前读数，并保留原始文件路径。

