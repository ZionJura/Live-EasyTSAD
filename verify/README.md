# Harness Verify 教学页

用浏览器直接打开 [dist/index.html](dist/index.html)。这是一个内联样式、脚本和源码摘录的单文件页面。

在仓库根目录运行以下命令生成页面。构建使用 Python 标准库，从当前工作树提取模板指定的源码行。

```sh
python3 verify/build.py
sha256sum verify/dist/index.html
```

维护入口是 [src/index.html](src/index.html)，生成脚本是 [build.py](build.py)。任务开始时当前检出中没有 `verify/` 目录或构建入口。本页沿用了相邻工作树 `sp1/harness-verify-doc` 的 `EasyTSAD/Harness/docs/harness-verify-guide.html` 的配色、卡片、代码块和折叠样式。

页面版本为 **v1.0**，核对的本仓库 HEAD 为 `686dc86eaf73e026a3bb9068283c2829a81f7abe`。源码行号对应该 HEAD 上的实际工作树。页面 SHA-256 为 `f9c6c6cf7a0f0549589f1947883c0080cd0a8be8dd1a777297e925af83890c4b`。

上游摘录取自同机上游检出的 `verify_evaluation/`，已保存在教学模板内。所读文件的 SHA-256 如下。

| 文件 | SHA-256 |
| --- | --- |
| `verify_evaluation/batch.py` | `83108579167c616a5d9d821f3253f5cdd8daddd045f5a7f80619ce7683c1b59e` |
| `verify_evaluation/probes/paired_probe.py` | `6006d670de547f5477ebc1c35254b962b5feb555422d9391cc278f089f7ea21a` |

样本取自 2026-12-03 的[归档交付回执](../leaderboard/artifacts/verify-sp1-20261203/COORDINATOR.md)。BeatGAN、SR、ICDiffAD 取自 `formal-rows.jsonl` 第 13、17、30 行。DIFR 取自 `benchmark-audit.jsonl` 第 474 行，并对照了工作树中的 NAB 运行产物。

## 验收记录

- 同一工作树重复构建，页面字节一致。HTML 结构、折叠控件、锚点、12 段源码、四个归档样本和 CSS 解析通过静态检查。主要文字及状态配色的最低抽查对比度为 5.81:1。
- 样本切换、`aria-pressed`、面板可见性及状态文本通过 Node 模拟元素检查。HTML 静态检查确认只有页内锚点，样式与脚本均内联，无外部资源引用。
- Playwright 1.56.1 的默认 Chromium 和已有的便携 Chromium（158.0.8127.0）均于启动时收到 `shutdown: Operation not permitted`。浏览器未加载页面。

浏览器补测时，将 `dist/index.html` 单独复制到空目录，用浏览器以本地文件打开。在 1440×900、390×844、320×568 视口核对首屏和展开源码后的布局。按 Tab 到 DIFR 按钮，用空格切换，再按 Tab 和 Enter 展开归档字段及源码。检查焦点框、当前样本文字、控制台以及网络面板，确认只有本地 HTML 加载。
