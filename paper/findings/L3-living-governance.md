# L3 活基准治理

## 版本时间线

- `20261204T080438Z-core-static-layout` 是当前发布 artifact 明确记录的回滚目标，包含 `release-benchmark.json`、`release-core-static-scores.json`、`DELIVERY.md` 与双入口 smoke/readback 证据。
- `20261208T035816Z` 是当前发布版本。`leaderboard/artifacts/release-20261208T035816Z/DELIVERY.md` 写明 81 方法、789 条去重结果，回滚目标为前一版本。`HEAD.txt` 为 `686dc86`。
- 当前 `leaderboard/public/benchmark.json`、`leaderboard/dist/benchmark.json`、`LiveLeaderBoard/results/benchmark.json` 的 revision 均为 `41fd6efd9810396211f6df28dc64ac476ff1452be78137e3367ae39392b78572`，三份结果结构均为 81/12/789。

## 降级与冲突处置

- ARIMA、CBLOF、KNN 在当前发布说明中被明确降级为 0 分 `未审计`，核心静态证据为 `missing_reference`，且不是通过臆造的静态分数填充。
- 发布说明写明 78 个已有方法沿用上一版本探测核验分和核心静态证据，新增三方法采用降级路径。该事实来自 `leaderboard/artifacts/release-20261208T035816Z/DELIVERY.md`。
- `benchmark.json` 的哈希覆盖率为 source_sha256 669/789、git_commit 530/789、git_dirty 530/789、manifest 789/789。Verify sidecar 实际字段为 candidate_source_sha256 与 reproduction 分数/状态，不能从该文件推导 bound_results manifest 哈希。

## 双入口哈希烟测

`leaderboard/artifacts/release-20261208T035816Z/DELIVERY.md` 及 `leaderboard/artifacts/release-20261208T035816Z/online-zr-zhang25.cn.sha256`、`leaderboard/artifacts/release-20261208T035816Z/online-zr-zhang25.cn.sha256` 记录 HTTP/HTTPS 两入口逐文件回读。`leaderboard/artifacts/release-20261208T035816Z/dist.sha256` 给出 dist bundle、benchmark、core-static-scores 等文件哈希。发布脚本 `publish-webhost.sh` 和 `rollback-webhost.sh` 位于 `leaderboard/artifacts/release-20261208T035816Z/` artifact 目录。当前可核的结论是“两入口与本地 dist 完全一致”这一发布记录存在，线上服务本身未在本轮触碰。

## 可复核命令

```bash
cat leaderboard/artifacts/release-20261208T035816Z/DELIVERY.md
cat leaderboard/artifacts/release-20261208T035816Z/{HEAD.txt,release-rollback-target.txt,dist.sha256}
python3 - <<'PY'
import json
for p in ['leaderboard/public/benchmark.json','leaderboard/dist/benchmark.json','LiveLeaderBoard/results/benchmark.json']:
 x=json.load(open(p)); print(p,x['revision'],len(x['methods']),len(x['results']))
PY
```

## 边界

时间线与降级均由仓库 artifacts 和本地 JSON 复核。线上哈希是已保存的发布回读证据，未在本轮重新访问远端服务，也未触碰 127.0.0.1:8767。
