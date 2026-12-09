# Verify 核验字段说明

数据文件：`verify_audit.csv`

| 字段名 | 含义 | 取值/格式 |
|---|---|---|
| `method_id` | 方法唯一标识 | 字符串 |
| `probe_score` | probeVerificationScore | 0、25、50、100 |
| `probe_reason` | 探针结果原因 | ok、timeout 等 JSON 原值 |
| `probe_dataset` | 探针数据集 | 字符串 |
| `probe_schema` | 探针协议 | 字符串 |
| `core_static_score` | coreStaticScore | 0–100 数值或空 |
| `core_evidence_status` | 静态证据状态 | comparable、partial_comparable、missing_reference |
| `verify_status` | 正式四级状态 | passed、failed、metrics_pending、materials_missing |
| `verify_total` | 正式加权总分 | 数值或空 |
| `verify_static` | 正式静态分 | 数值或空 |
| `verify_dynamic` | 正式动态分 | 数值或空 |
| `verify_detail` | 核验说明 | 中文文本 |
| `candidate_source_sha256` | 候选源码哈希 | SHA-256 或空 |
| `benchmark_revision` | 绑定榜单 revision | SHA-256 |
