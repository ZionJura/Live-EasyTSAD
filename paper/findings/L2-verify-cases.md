# L2 Verify 案例

## 探针核验的两种口径

当前发布 `leaderboard/public/benchmark.json` 的 `methods[].probeVerificationScore` 得分档为 100/50/25/0 分，分别对应 47/2/17/15 个方法。另一个独立口径是失败原因六分类，即 `ok=47`、`dependency_unavailable=12`、`timeout=10`、`method_execution_failed=7`、`output_contract_failed=2`、`未审计=3`。得分档按 `probeVerificationScore` 统计，失败原因按 `probeVerification.reason` 统计，两组数字回答不同问题。

### 得分档分布

本表只统计探针得分字段，不统计失败原因分类。

|探针得分|方法数|证据字段|
|---:|---:|---|
|100|47|`benchmark.json:methods[].probeVerificationScore`|
|50|2|同上|
|25|17|同上|
|0|15|同上|

### 失败原因六分类

本表只统计探针失败原因字段，不把原因数量解释为得分档数量。

|原因|数量|代表方法|证据字段|
|---|---:|---|---|
|ok|47|11 个正式 passed 中的 AFMF、AxonAD、CST_GL 等|`benchmark.json:methods[].probeVerification`|
|dependency_unavailable|12|CGAD、CoInception、VANAD|同上|
|timeout|10|AutoTSAD、CAD、OFA、TFAD|同上|
|method_execution_failed|7|FITS、ICDiffAD、SAND、telemanom|同上|
|output_contract_failed|2|LSTMADalpha、LSTMADbeta|同上|
|未审计|3|ARIMA、CBLOF、KNN|同上|

## Static 全表

`leaderboard/public/core-static-scores.json` 当前有 81 个方法，其中 7 个 `coreStaticScore >= 80`：AFMF 81.10、DCdetector 98.36、FITS 93.46、NeuTraL_AD 88.00、SLMR 88.00、TimesNet 94.32、TranAD 87.84。13 个为 `evidenceStatus=missing_reference`：AE、AR、ARIMA、CBLOF、Diff、KNN、LOF、LSTMADalpha、LSTMADbeta、MTAD_GAT、OCSVM、SubLOF、SubOCSVM。其余状态和分数以该 JSON 为准。

## 正式 verify 近门槛复核

`leaderboard/verify-scores.json` 的正式分数使用 `total = 0.4 * static + 0.6 * dynamic`。只读重算如下。

|方法|static|dynamic|重算|文件 total|状态|
|---|---:|---:|---:|---:|---|
|NSIBF|80.12|74.626556|76.8239336|76.8239|failed|
|PAI|47.48|100.0|78.992|78.992|failed|
|TFAD|68.39|87.354955|79.768973|79.769|failed|

正式 `passed` 状态共 11 个：AFMF、AxonAD、CGAD、CST_GL、CoInception、ContrastAD、DecomposedTransAD、DyEdgeGAT、FCVAE、STGAT_MAD、VACE。NSIBF/PAI/TFAD 的 `reproduction.detail` 都明确写有“榜单指标待复算”，因此近门槛分数是审计结果，不应写成通过。

## 可复核命令

```bash
python3 - <<'PY'
import json,collections
b=json.load(open('leaderboard/public/benchmark.json'))
print(collections.Counter(m['probeVerification']['reason'] for m in b['methods']))
c=json.load(open('leaderboard/public/core-static-scores.json'))['methods']
print([(k,v['coreStaticScore']) for k,v in c.items() if v['coreStaticScore']>=80])
print([k for k,v in c.items() if v['evidenceStatus']=='missing_reference'])
v=json.load(open('leaderboard/verify-scores.json'))['methods']
for m in ('NSIBF','PAI','TFAD'):
 s=v[m]['reproduction']['static']; d=v[m]['reproduction']['dynamic']; print(m,0.4*s+0.6*d,v[m]['reproduction']['total'])
print([k for k,x in v.items() if x.get('reproduction',{}).get('status')=='passed'])
PY
```

## 边界

这些计数来自当前公开 JSON 和侧车文件。交接中“7 个 ≥80、13 个 missing_reference”与当前侧车一致。Probe 的代表方法只证明该次 probe 原因字段，不代表方法在所有数据集、协议或环境下均失败。

### Static 分级全表（81 方法）

按 `coreStaticScore` 与 `evidenceStatus` 分组如下，数值均来自 `leaderboard/public/core-static-scores.json`。

|分组|数量|方法|
|---|---:|---|
|`missing_reference`|13|AE, AR, ARIMA, CBLOF, Diff, KNN, LOF, LSTMADalpha, LSTMADbeta, MTAD_GAT, OCSVM, SubLOF, SubOCSVM|
|`comparable`|4|DCdetector, FITS, TimesNet, TranAD|
|`partial_comparable`|64|AFMF, ALoRa_T, Adversarial_HMM_augmentation, AutoTSAD, AxonAD, CAD, CANDI, CGAD, COCA, COUTA, CST_GL, CoAD, CoInception, ContrastAD, CrossAD, CutAddPaste, DIFR, DLinear, DTAAD, DecomposedTransAD, Donut, DyEdgeGAT, EncDecAD, FCVAE, GTA, HBOS, HCFM, HYDRA, ICDiffAD, IDK_TS, IMDiffusion, KAD_Disformer, KAN_AD, KMeans, LODA, LatentFlow, LeftSTAMPi, MAD_GAN, MAN_QSM, MEMTO, MTGFLOW, MatrixProfile, NLinear, NSIBF, NeuTraL_AD, OFA, PAI, PRISM, PaAno, SAND, SARAD, SARIMA, SLMR, SRCNN, STGAT_MAD, StatThreshold, TFAD, Torsk, USAD, VACE, VAE, VANAD, ZMS, telemanom|
|score [0,25)|19|AE=0, AR=0, ARIMA=0, CBLOF=0, COUTA=17.81, Diff=0, HYDRA=18.83, KNN=0, LOF=0, LSTMADalpha=0, LSTMADbeta=0, MTAD_GAT=0, MatrixProfile=17.25, OCSVM=0, PAI=21.02, SubLOF=0, SubOCSVM=0, USAD=24.01, ZMS=19.04|
|score [25,50)|30|Adversarial_HMM_augmentation=34.15, AutoTSAD=32.48, CAD=46.36, CGAD=48.92, COCA=35.25, CoAD=37.55, CutAddPaste=42.53, DecomposedTransAD=46.76, DyEdgeGAT=43.01, FCVAE=37.01, HBOS=45, HCFM=33.68, ICDiffAD=34.17, IDK_TS=27.45, IMDiffusion=45.05, KAD_Disformer=49.3, KAN_AD=45.08, LODA=36, LatentFlow=44.42, MAD_GAN=49.52, MAN_QSM=33.58, MEMTO=33.23, MTGFLOW=37.17, SAND=40.36, SARAD=41.09, SRCNN=45, StatThreshold=41.55, TFAD=43.76, VAE=45, telemanom=30.57|
|score [50,75)|25|ALoRa_T=51.2, AxonAD=54, CANDI=54.64, CST_GL=59.88, CoInception=57.82, ContrastAD=58.73, CrossAD=55.18, DIFR=65.64, DLinear=61, DTAAD=51.81, Donut=55.2, EncDecAD=53, GTA=65.5, KMeans=54, LeftSTAMPi=63, NLinear=64.52, NSIBF=50.16, OFA=58.55, PRISM=66.49, PaAno=60.37, SARIMA=57, STGAT_MAD=58.7, Torsk=69, VACE=57.15, VANAD=50.29|
|score [75,80)|0|—|
|score [80,100]|7|AFMF=81.1, DCdetector=98.36, FITS=93.46, NeuTraL_AD=88, SLMR=88, TimesNet=94.32, TranAD=87.84|
