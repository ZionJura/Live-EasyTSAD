# 统一榜结果字段说明

数据文件：`benchmark_results.csv`

| 字段名 | 含义 | 取值/格式 |
|---|---|---|
| `method_id` | 方法唯一标识，与榜单 methods[].id 对齐 | 字符串 |
| `method_name` | 展示名称 | 字符串 |
| `dataset_id` | 数据集唯一标识 | 字符串 |
| `schema` | 训练/评测协议 | naive、mts、zero_shot、all_in_one、zero_shot_cross_ds |
| `event_f1` | 事件级 F1 | 0–1 数值或空 |
| `point_f1` | 点级 F1 | 0–1 数值或空 |
| `auprc` | 点级 AUPRC | 0–1 数值或空 |
| `manifest` | 运行 manifest 路径 | 仓库相对路径 |
| `source_sha256` | 结果来源哈希 | SHA-256 字符串 |
| `git_commit` | 运行代码 commit | Git SHA |
| `git_dirty` | 运行时工作树是否有改动 | true/false |
| `static_score` | 方法级静态分 | 数值或空 |
| `probe_score` | 探测核验分 | 0、25、50、100 或空 |
| `probe_reason` | 探测结果原因 | ok、dependency_unavailable、timeout、method_execution_failed、output_contract_failed、未审计 |
| `evidence_status` | 静态证据状态 | comparable、partial_comparable、missing_reference |
| `benchmark_revision` | 榜单 revision | SHA-256 |
