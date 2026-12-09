# 待复现论文和评测补跑

每个方法按官方实现和 EasyTSAD 适配证据选择评测协议。表中的完成项按完整结果文件和运行记录核对。使用 `scripts/harness coverage METHOD` 查看当前缺项。

在论文表填写方法名、官方 GitHub 仓库和论文链接后，可用 `scripts/harness queue-list` 批量提交新增论文。

Harness 已提交本页的新论文和已有方法续跑。已通过校验的结果会自动更新两份本地榜单快照。下表更新于 2026-11-22 15:15 UTC。

| 方法 | 官方代码 | 论文 | Harness 工作 |
|---|---|---|---|
| PaAno | [仓库](https://github.com/jinnnju/PaAno) | [论文](https://arxiv.org/abs/2602.01359) | UTS/Naive 6/6、MTS 5/5，已完成 |
| MindTS | [仓库](https://github.com/decisionintelligence/MindTS) | [论文](https://arxiv.org/abs/2603.21612) | 已导入六套官方数值和文本数据。短训练和推理通过，正式 EWJ 评测触发 CUDA OOM |
| LatentFlow | [仓库](https://github.com/SunboTax/LatentFlow) | 见现有任务 | MTS 5/5，已完成，含 PSM-ffill-v1 和 SWaT |
| ICDiffAD | [仓库](https://github.com/ZhangFan21/ICDiffAD) | [论文](https://proceedings.iclr.cc/paper_files/paper/2026/file/59a9cc95f046e9125d8816ef971873e7-Paper-Conference.pdf) | MSL 触发 CUDA OOM，已暂停 |
| HYDRA | [仓库](https://github.com/TheDatumOrg/HYDRA) | 见现有任务 | UTS/Naive 6/6、MTS 5/5（含 PSM-ffill-v1），已完成 |
| CoAD | [仓库](https://github.com/richard-tang199/CoAD) | [论文](https://arxiv.org/abs/2605.26193) | UTS/Naive 6/6，已完成 |
| CANDI | [仓库](https://github.com/kimanki/CANDI) | 见现有任务 | MTS 已有 MSL、PSM-ffill-v1、SMAP、SMD，SWaT 因 CUDA OOM 暂停 |
| HCFM | [仓库](https://github.com/TrustAIoT/HCFM__time-series-anomaly) | [论文](https://arxiv.org/abs/2610.25059) | NAB、TODS、AIOPS 已完整上榜，WSD 评测中（87/210 条曲线） |
| CutAddPaste | [仓库](https://github.com/ruiking04/CutAddPaste) | [论文](https://yangrenyu.github.io/paper/kdd2024-cap.pdf) | UTS/Naive 6/6、MTS 5/5（含 PSM-ffill-v1），已完成 |
| DualTF | [仓库](https://github.com/kaist-dmlab/DualTF) | [论文](https://bslee.w3.uvm.edu/papers/Dual-TF_camera_ready_WWW2024.pdf) | 已暂停。兼容的 CUDA 12.4 环境通过时间域分支测试，频域分支在源码默认参数下触发 CUDA OOM |
| IMDiffusion | [仓库](https://github.com/17000cyh/IMDiffusion) | [论文](https://arxiv.org/abs/2307.00754) | 改用数学注意力后，NAB、TODS 已完整上榜，AIOPS 评测中（12/29 条曲线） |
| AutoTSAD | [仓库](https://github.com/HPI-Information-Systems/AutoTSAD) | [论文](https://www.vldb.org/pvldb/vol17/p2987-schmidl.pdf) | `unlabeled-fixed-v2` 使用无标签目标信号生成合成训练数据和固定组合。NAB、TODS 已完整上榜。AIOPS 已打分 28/29 条曲线，最后一条仍在运行 GrammarViz |
| VANAD | [仓库](https://github.com/PenyChen/VAN-AD) | [论文](https://arxiv.org/abs/2603.26842) | UTS/Naive 6/6、UTS/Zero-shot 6/6、MTS 5/5，已完成 |
| CAD | [仓库](https://github.com/dawnvince/MTS_CAD) | [论文](https://arxiv.org/abs/2308.08915) | UTS/Naive 6/6、MTS 5/5（含 PSM-ffill-v1），已完成 |

CrossAD 和 DIFR 的现有适配器均已完成 UTS/Naive 的六个数据集。若以后有其他协议的适配证据，再加入相应的评测项。

Harness 自动发现的新 MTS 计划使用 `PSM-ffill-v1`，缺少该版本时会在首次评测前从本地 PSM 生成。也可以运行 `envs/harness/venv/bin/python -m LiveLeaderBoard.pipeline.dataset_variants` 单独生成。原始训练集的 4,195 个 NaN 与 eBay 发布的 CSV 缺失位置一致，测试集没有 NaN。新版对 12 个受影响通道分别使用最近一次历史观测填补，保留已有观测、训练和测试划分以及标签。运行 manifest 记录规则和文件哈希，榜单用数据集名称区分版本。NPSR 附录 C 对 PSM 也采用前向填充，并另有降采样。eBay 官方示例采用零填补。[NPSR，附录 C](https://papers.nips.cc/paper_files/paper/2023/file/f1cf02ce09757f57c3b93c0db83181e0-Paper-Conference.pdf#page=15) · [eBay 官方示例](https://github.com/eBay/RANSynCoders/blob/main/example.ipynb)

已有结果的早期榜单基线完成了 UTS/Naive。首次评测失败的旧基线和其他协议的补跑在下表维护。

| 方法 | 待补协议 |
|---|---|
| FITS | UTS/All-in-one 6/6、UTS/Zero-shot 6/6，已完成 |
| AE | UTS/All-in-one 6/6、UTS/Zero-shot 6/6，已完成 |
| Donut | UTS/All-in-one 6/6、UTS/Zero-shot 6/6，已完成 |
| DCdetector | UTS/All-in-one 6/6、UTS/Zero-shot 6/6，已完成 |
| FCVAE | UTS/All-in-one 6/6、UTS/Zero-shot 6/6，已完成 |
| EncDecAD | UTS/All-in-one 6/6、UTS/Zero-shot 6/6，已完成 |
| SubLOF | UTS/All-in-one 6/6、UTS/Zero-shot 6/6，已完成 |
| SubOCSVM | UTS/All-in-one 已完成 NAB 和 TODS。AIOPS 联合训练包含约 307 万个窗口，核 SVM 拟合已运行约 47 小时，持续占用约一个 CPU 核心，尚无首条分数或拟合进度 |
| LSTMADalpha | UTS/All-in-one 6/6、UTS/Zero-shot 6/6，已完成 |
| LSTMADbeta | UTS/All-in-one 6/6、UTS/Zero-shot 6/6，已完成 |
| SRCNN | UTS/All-in-one 6/6、UTS/Zero-shot 6/6，已完成 |
| TranAD | UTS/All-in-one 6/6、UTS/Zero-shot 6/6，已完成 |
| [TFAD](https://arxiv.org/abs/2210.09693) | UTS/Naive 已完成 NAB、TODS，AIOPS 触发 CUDA OOM，已暂停 |
| [TimesNet](https://arxiv.org/abs/2210.02186) | UTS/Naive 6/6、UTS/All-in-one 6/6、UTS/Zero-shot 6/6，已完成 |
| [OFA](https://arxiv.org/abs/2302.11939) | UTS/Naive 已完成 NAB、TODS。AIOPS 在完成 25/29 条曲线后触发 CUDA OOM，已暂停 |
| AnomalyTransformer | 旧版 NAB 运行触发 CUDA OOM，暂搁置 |
| AR | UTS/All-in-one 6/6、UTS/Zero-shot 6/6、UTS/Zero-shot cross-dataset（目标 UCR）1/1，已完成 |

AutoTSAD 在 NAB 的 `Twitter_volume_UPS` 和 TODS 的 `123` 曲线上使用相同的输入、种子和线程限制对照了串行 SQLite 与四个 worker 的 Journal 后端。NAB 串行和并行用时约 829 秒和 296 秒，最大逐点差值约为 `2.48e-6`。TODS 串行和并行用时约 707 秒和 318 秒，最大逐点差值约为 `4.78e-6`。两条曲线的三项榜单指标都一致。当前正式评测继续使用已登记的串行配置。
