# 双机队列字段说明

数据文件：`queue_tasks.csv`

| 字段名 | 含义 | 取值/格式 |
|---|---|---|
| `task_id` | 队列项 ID | 字符串 |
| `method_id` | 方法/任务标识 | 字符串 |
| `dataset_id` | 数据集标识，队列项未拆分时为空 | 字符串或空 |
| `machine` | 分配机器 | local、peer-runner、unassigned |
| `status` | 队列状态 | done、running、assigned、queued、blocked 等原值 |
| `batch` | 批次标签 | 字符串 |
| `category` | 方法类别 | 字符串 |
| `attempt` | 尝试次数 | 整数 |
| `authorized` | 授权字段 | true/false 或空 |
| `reason` | 状态/失败原因摘要 | 字符串 |
| `log_path` | 日志路径 | 路径或空 |
| `source_path` | 来源文件路径 | 路径或空 |
| `updated_at` | 更新时间 | ISO-8601 UTC |
| `queue_source` | 原始数据文件 | 绝对路径 |
