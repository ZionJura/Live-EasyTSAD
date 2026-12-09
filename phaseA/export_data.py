#!/usr/bin/env python3
"""Export Phase A CSVs from the repository's pinned publication and queue files."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "data"
BENCH = ROOT / "leaderboard/public/benchmark.json"
STATIC = ROOT / "leaderboard/public/core-static-scores.json"
VERIFY = ROOT / "leaderboard/verify-scores.json"
QUEUE = Path("/home/v-zzr25/easytsad-orchestrator/queue/state.json")


def write_csv(name: str, fields: list[str], rows: list[dict]) -> None:
    path = OUT / name
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def doc(name: str, title: str, rows: list[tuple[str, str, str]]) -> None:
    lines = [f"# {title}", "", f"数据文件：`{name}`", "", "| 字段名 | 含义 | 取值/格式 |", "|---|---|---|"]
    lines += [f"| `{a}` | {b} | {c} |" for a, b, c in rows]
    (OUT / name.replace(".csv", "_fields.md")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    benchmark = json.loads(BENCH.read_text())
    static = json.loads(STATIC.read_text())["methods"]
    verify = json.loads(VERIFY.read_text())["methods"]

    benchmark_fields = ["method_id", "method_name", "dataset_id", "schema", "event_f1", "point_f1", "auprc", "manifest", "source_sha256", "git_commit", "git_dirty", "static_score", "probe_score", "probe_reason", "evidence_status", "benchmark_revision"]
    benchmark_rows = []
    methods = {m["id"]: m for m in benchmark["methods"]}
    for r in benchmark["results"]:
        m = methods.get(r["method"], {})
        benchmark_rows.append({
            "method_id": r["method"], "method_name": m.get("name", r["method"]), "dataset_id": r["dataset"], "schema": r.get("schema", ""),
            "event_f1": r.get("metrics", {}).get("event_f1", ""), "point_f1": r.get("metrics", {}).get("point_f1", ""), "auprc": r.get("metrics", {}).get("auprc", ""),
            "manifest": r.get("manifest", ""), "source_sha256": r.get("source_sha256", ""), "git_commit": r.get("git_commit", ""), "git_dirty": r.get("git_dirty", ""),
            "static_score": m.get("staticScore", ""), "probe_score": m.get("probeVerificationScore", ""), "probe_reason": m.get("probeVerification", {}).get("reason", ""),
            "evidence_status": static.get(r["method"], {}).get("evidenceStatus", ""), "benchmark_revision": benchmark.get("revision", "")})
    write_csv("benchmark_results.csv", benchmark_fields, benchmark_rows)
    doc("benchmark_results.csv", "统一榜结果字段说明", [
        ("method_id", "方法唯一标识，与榜单 methods[].id 对齐", "字符串"), ("method_name", "展示名称", "字符串"), ("dataset_id", "数据集唯一标识", "字符串"), ("schema", "训练/评测协议", "naive、mts、zero_shot、all_in_one、zero_shot_cross_ds"),
        ("event_f1", "事件级 F1", "0–1 数值或空"), ("point_f1", "点级 F1", "0–1 数值或空"), ("auprc", "点级 AUPRC", "0–1 数值或空"), ("manifest", "运行 manifest 路径", "仓库相对路径"), ("source_sha256", "结果来源哈希", "SHA-256 字符串"), ("git_commit", "运行代码 commit", "Git SHA"), ("git_dirty", "运行时工作树是否有改动", "true/false"), ("static_score", "方法级静态分", "数值或空"), ("probe_score", "探测核验分", "0、25、50、100 或空"), ("probe_reason", "探测结果原因", "ok、dependency_unavailable、timeout、method_execution_failed、output_contract_failed、未审计"), ("evidence_status", "静态证据状态", "comparable、partial_comparable、missing_reference"), ("benchmark_revision", "榜单 revision", "SHA-256")])

    verify_fields = ["method_id", "probe_score", "probe_reason", "probe_dataset", "probe_schema", "core_static_score", "core_evidence_status", "verify_status", "verify_total", "verify_static", "verify_dynamic", "verify_detail", "candidate_source_sha256", "benchmark_revision"]
    verify_rows = []
    for mid in sorted(methods):
        m = methods[mid]
        c = static.get(mid, {})
        v = verify.get(mid, {})
        rep = v.get("reproduction", {})
        probe = m.get("probeVerification", {})
        verify_rows.append({"method_id": mid, "probe_score": m.get("probeVerificationScore", ""), "probe_reason": probe.get("reason", "未审计"), "probe_dataset": probe.get("dataset", ""), "probe_schema": probe.get("schema", ""), "core_static_score": c.get("coreStaticScore", ""), "core_evidence_status": c.get("evidenceStatus", ""), "verify_status": rep.get("status", "缺材料"), "verify_total": rep.get("total", ""), "verify_static": rep.get("static", ""), "verify_dynamic": rep.get("dynamic", ""), "verify_detail": rep.get("detail", ""), "candidate_source_sha256": v.get("candidate_source_sha256", ""), "benchmark_revision": benchmark.get("revision", "")})
    write_csv("verify_audit.csv", verify_fields, verify_rows)
    doc("verify_audit.csv", "Verify 核验字段说明", [
        ("method_id", "方法唯一标识", "字符串"), ("probe_score", "probeVerificationScore", "0、25、50、100"), ("probe_reason", "探针结果原因", "ok、timeout 等 JSON 原值"), ("probe_dataset", "探针数据集", "字符串"), ("probe_schema", "探针协议", "字符串"), ("core_static_score", "coreStaticScore", "0–100 数值或空"), ("core_evidence_status", "静态证据状态", "comparable、partial_comparable、missing_reference"), ("verify_status", "正式四级状态", "passed、failed、metrics_pending、materials_missing"), ("verify_total", "正式加权总分", "数值或空"), ("verify_static", "正式静态分", "数值或空"), ("verify_dynamic", "正式动态分", "数值或空"), ("verify_detail", "核验说明", "中文文本"), ("candidate_source_sha256", "候选源码哈希", "SHA-256 或空"), ("benchmark_revision", "绑定榜单 revision", "SHA-256")])

    queue = json.loads(QUEUE.read_text()) if QUEUE.exists() else {"items": {}}
    queue_fields = ["task_id", "method_id", "dataset_id", "machine", "status", "batch", "category", "attempt", "authorized", "reason", "log_path", "source_path", "updated_at", "queue_source"]
    queue_rows = []
    for item in sorted(queue.get("items", {}).values(), key=lambda x: (x.get("machine") or "", x.get("name") or "")):
        queue_rows.append({"task_id": item.get("id", ""), "method_id": item.get("taskId") or item.get("name", ""), "dataset_id": item.get("dataset") or item.get("dataset_id", ""), "machine": item.get("machine") or "unassigned", "status": item.get("status", ""), "batch": item.get("batch", ""), "category": item.get("category", ""), "attempt": item.get("attempt", ""), "authorized": item.get("authorized", ""), "reason": item.get("reason", ""), "log_path": item.get("logPath") or "", "source_path": item.get("sourcePath") or "", "updated_at": item.get("updatedAt", ""), "queue_source": str(QUEUE)})
    write_csv("queue_tasks.csv", queue_fields, queue_rows)
    doc("queue_tasks.csv", "双机队列字段说明", [
        ("task_id", "队列项 ID", "字符串"), ("method_id", "方法/任务标识", "字符串"), ("dataset_id", "数据集标识，队列项未拆分时为空", "字符串或空"), ("machine", "分配机器", "local、zzr2、unassigned"), ("status", "队列状态", "done、running、assigned、queued、blocked 等原值"), ("batch", "批次标签", "字符串"), ("category", "方法类别", "字符串"), ("attempt", "尝试次数", "整数"), ("authorized", "授权字段", "true/false 或空"), ("reason", "状态/失败原因摘要", "字符串"), ("log_path", "日志路径", "路径或空"), ("source_path", "来源文件路径", "路径或空"), ("updated_at", "更新时间", "ISO-8601 UTC"), ("queue_source", "原始数据文件", "绝对路径")])
    failure_rows = [r for r in queue_rows if r["status"] in {"failed", "paused", "cancelled", "canceled", "blocked"}]
    write_csv("queue_failures_paused.csv", queue_fields, failure_rows)
    doc("queue_failures_paused.csv", "失败、暂停与拦截清单字段说明", [(f, "同 queue_tasks.csv", "同 queue_tasks.csv 定义") for f in queue_fields])
    summary = {"benchmark_rows": len(benchmark_rows), "method_count": len(benchmark["methods"]), "dataset_count": len(benchmark["datasets"]), "benchmark_revision": benchmark.get("revision"), "verify_rows": len(verify_rows), "queue_rows": len(queue_rows), "queue_machine_counts": {}, "queue_status_counts": {}}
    from collections import Counter
    summary["queue_machine_counts"] = dict(Counter(r["machine"] for r in queue_rows))
    summary["queue_status_counts"] = dict(Counter(r["status"] for r in queue_rows))
    (OUT / "export_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
