#!/usr/bin/env python3
"""Render the five paper figures with only the Python standard library.

The script writes SVGs and Mermaid sources beside itself. It does not inspect
datasets or modify repository files outside paper/figures/.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]

BG = "#f7f8fb"
INK = "#172033"
MUTED = "#536176"
LINE = "#9aa8ba"
BLUE = "#2563eb"
TEAL = "#0f766e"
PURPLE = "#6d28d9"
AMBER = "#b45309"
RED = "#b91c1c"
GREEN = "#15803d"
PALE = {"blue": "#e8efff", "teal": "#e5f6f3", "purple": "#f0e9ff", "amber": "#fff3dc", "red": "#fee9e7", "green": "#e8f6ed", "gray": "#eef2f7"}


def esc(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def svg_open(w: int, h: int, title: str, subtitle: str = "") -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{esc(title)}</title><desc id="desc">{esc(subtitle or title)}</desc>',
            '<style>text{font-family:Inter,Arial,sans-serif;fill:#172033} .small{font-size:19px;fill:#536176} .tiny{font-size:15px;fill:#536176} .label{font-size:22px;font-weight:600} .title{font-size:34px;font-weight:700} .box{stroke:#9aa8ba;stroke-width:2} .arrow{stroke:#536176;stroke-width:3;fill:none;marker-end:url(#arrow)}</style>',
            '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#536176"/></marker></defs>',
            f'<rect width="{w}" height="{h}" fill="{BG}"/>']


def finish(lines: list[str], out: Path) -> None:
    lines.append("</svg>")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def rect(lines, x, y, w, h, fill, stroke=LINE, r=14, sw=2):
    lines.append(f'<rect class="box" x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def text(lines, x, y, value, cls="small", anchor="start"):
    lines.append(f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{esc(value)}</text>')


def multiline(lines, x, y, values, cls="small", gap=26, anchor="start"):
    for i, value in enumerate(values):
        text(lines, x, y + i * gap, value, cls, anchor)


def arrow(lines, x1, y1, x2, y2, dashed=False):
    dash = ' stroke-dasharray="8 7"' if dashed else ""
    lines.append(f'<path class="arrow" d="M{x1},{y1} L{x2},{y2}"{dash}/>')


def render_fig1():
    w, h = 1600, 1030
    L = svg_open(w, h, "EasyTSAD system architecture", "Five layers from the EasyTSAD base to the public leaderboard and API")
    text(L, 70, 62, "EasyTSAD: reproducible time-series anomaly detection", "title")
    text(L, 70, 96, "Five layers expose the repository's implemented control, verification, and release paths", "small")
    layers = [
        ("L0  EasyTSAD base", "Controller · DataFactory · TrainingSchema", "Evaluations · Methods · Exptools · Plots · Runtime", "blue"),
        ("L1  Agentic Harness automation", "EasyTSAD/Harness/tsad_harness", "Harness/tasks/<Method> · scripts/harness · envs/registry.toml", "teal"),
        ("L2  Verify multi-layer checks", "verify/ · scripts/probe_verify.py", "probe verification · static evidence · dynamic execution · SHA-256 bindings", "purple"),
        ("L3  Versioned release governance", "LiveLeaderBoard/pipeline · LiveLeaderBoard/catalog.toml", "leaderboard/artifacts · publish / rollback · benchmark revisions", "amber"),
        ("L4  Public leaderboard + API", "leaderboard/public · leaderboard/dist", "benchmark.json · HTTP/HTTPS entry points · React leaderboard", "green"),
    ]
    x, y, bw, bh, gap = 90, 145, 1420, 145, 34
    for i, (head, a, b, color) in enumerate(layers):
        yy = y + i * (bh + gap)
        rect(L, x, yy, bw, bh, PALE[color], {"blue": BLUE, "teal": TEAL, "purple": PURPLE, "amber": AMBER, "green": GREEN}[color])
        text(L, x + 32, yy + 43, head, "label")
        text(L, x + 32, yy + 82, a, "small")
        text(L, x + 32, yy + 112, b, "small")
        if i < len(layers) - 1:
            arrow(L, x + bw / 2, yy + bh + 5, x + bw / 2, yy + bh + gap - 7)
    text(L, 800, 1000, "Repository paths are shown exactly as implemented; no orchestrator/federated module is implied.", "tiny", "middle")
    finish(L, OUT / "fig1_system_architecture.svg")
    (OUT / "fig1_system_architecture.mmd").write_text("""flowchart TB\n  L0["L0 EasyTSAD base<br/>Controller · DataFactory · TrainingSchema<br/>Evaluations · Methods · Exptools · Plots · Runtime"]\n  L1["L1 Agentic Harness automation<br/>EasyTSAD/Harness/tsad_harness<br/>Harness/tasks/&lt;Method&gt; · scripts/harness · envs/registry.toml"]\n  L2["L2 Verify multi-layer checks<br/>verify/ · scripts/probe_verify.py<br/>probe · static evidence · dynamic execution · SHA-256"]\n  L3["L3 Versioned release governance<br/>LiveLeaderBoard/pipeline · LiveLeaderBoard/catalog.toml<br/>leaderboard/artifacts · publish / rollback"]\n  L4["L4 Public leaderboard + API<br/>leaderboard/public · leaderboard/dist<br/>benchmark.json · HTTP/HTTPS entry points"]\n  L0 --> L1 --> L2 --> L3 --> L4\n""", encoding="utf-8")


def render_fig2():
    w, h = 1600, 980
    L = svg_open(w, h, "Harness lifecycle", "Task lifecycle and repair loop")
    text(L, 70, 62, "Harness lifecycle", "title")
    text(L, 70, 96, "Task phases from EasyTSAD/Harness/tsad_harness/task.py", "small")
    phases = [
        ("FETCH", "paper + official source", "sourceDiscovery", "blue"),
        ("RESEARCH", "paper / config / environment", "structured research artifacts", "teal"),
        ("IMPLEMENT", "BaseMethod adapter", "method + isolated UV environment", "purple"),
        ("EVALUATE", "train + score + metrics", "job.heartbeat · leases · empty-result guard", "amber"),
        ("REPORT", "dual benchmark export", "LiveLeaderBoard/results + leaderboard/public", "green"),
        ("DONE", "completed task", "state.json + journal.jsonl", "green"),
    ]
    x0, y, bw, bh, gap = 70, 220, 220, 160, 45
    for i, (name, line1, line2, color) in enumerate(phases):
        x = x0 + i * (bw + gap)
        rect(L, x, y, bw, bh, PALE[color], {"blue": BLUE, "teal": TEAL, "purple": PURPLE, "amber": AMBER, "green": GREEN}[color])
        text(L, x + bw/2, y + 48, name, "label", "middle")
        text(L, x + bw/2, y + 88, line1, "small", "middle")
        text(L, x + bw/2, y + 122, line2, "tiny", "middle")
        if i < len(phases) - 1: arrow(L, x + bw + 5, y + bh/2, x + bw + gap - 8, y + bh/2)
    # repair loop
    rect(L, 540, 500, 420, 170, PALE["red"], RED)
    text(L, 750, 540, "DIAGNOSE", "label", "middle")
    multiline(L, 750, 580, ["execution / shape / alignment / preprocessing", "failure evidence and bounded repair rounds"], "small", 30, "middle")
    arrow(L, 900, 380, 900, 500, True)
    arrow(L, 540, 585, 510, 585, True)
    arrow(L, 510, 585, 510, 430, True)
    arrow(L, 510, 430, 710, 430, True)
    arrow(L, 710, 430, 710, 380, True)
    text(L, 410, 720, "EVALUATE → DIAGNOSE → IMPLEMENT", "small", "middle")
    text(L, 70, 820, "Safeguards carried across phases", "label")
    safeguards = [
        ("Isolation", "uv environments per method · envs/registry.toml"),
        ("Supervision", "job.heartbeat · leases(method:* / environment:* / gpu:*)"),
        ("Output guards", "empty-result protection · nonfinite / wrong-shape / constant / all-zero checks"),
        ("Traceability", "manifest · result · input_binding · source SHA-256"),
    ]
    for i, (a, b) in enumerate(safeguards):
        xx = 70 + (i % 2) * 760; yy = 860 + (i // 2) * 52
        text(L, xx, yy, f"{a}: {b}", "small")
    finish(L, OUT / "fig2_harness_lifecycle.svg")
    (OUT / "fig2_harness_lifecycle.mmd").write_text("""flowchart LR\n  F[FETCH<br/>paper + official source] --> R[RESEARCH<br/>structured artifacts] --> I[IMPLEMENT<br/>BaseMethod adapter] --> E[EVALUATE<br/>train + score + metrics] --> P[REPORT<br/>dual benchmark export] --> D[DONE]\n  E --> X[DIAGNOSE<br/>failure evidence + bounded repair] --> I\n""", encoding="utf-8")


def render_fig3():
    w, h = 1600, 1060
    L = svg_open(w, h, "Verify pipeline", "Probe, static, and dynamic verification with formal threshold")
    text(L, 70, 62, "Verify pipeline", "title")
    text(L, 70, 96, "Evidence flows through three gates before a method is released", "small")
    cols = [("1  Probe verification", BLUE, ["4 checks × 25 points", "entry instantiation", "training + scoring", "1-D finite score, aligned length", "metric recomputation"]),
            ("2  Core static score", PURPLE, ["structure 45%", "training 30%", "loss 25%", "comparable / partial / missing_reference"]),
            ("3  Formal dynamic verify", TEAL, ["static + dynamic evidence", "SHA-256 input binding", "source + result integrity", "strict decision: total > 80"])]
    x0, y, bw, bh, gap = 70, 165, 455, 280, 52
    for i, (head, color, items) in enumerate(cols):
        x=x0+i*(bw+gap); rect(L,x,y,bw,bh, "#fff", color)
        text(L,x+24,y+44,head,"label")
        for j,item in enumerate(items): text(L,x+30,y+88+j*37,item,"small")
        if i<2: arrow(L,x+bw+5,y+bh/2,x+bw+gap-10,y+bh/2)
    # distribution panels
    rect(L, 70, 500, 700, 220, PALE["blue"], BLUE)
    text(L, 95, 540, "Coverage snapshot", "label")
    text(L, 95, 580, "Probe score 100 / 50 / 25 / 0", "small")
    text(L, 95, 618, "47 / 2 / 17 / 15 methods", "label")
    text(L, 95, 660, "Static categories", "small")
    text(L, 95, 698, "4 comparable · 64 partial · 13 missing_reference", "label")
    rect(L, 820, 500, 710, 220, PALE["teal"], TEAL)
    text(L, 845, 540, "Formal status snapshot", "label")
    text(L, 845, 580, "78 methods in verify-scores.json", "small")
    text(L, 845, 618, "11 passed · 3 failed · 45 metrics_pending · 19 materials_missing", "label")
    text(L, 845, 660, "Weighted score", "small")
    text(L, 845, 698, "total = 0.4 × static + 0.6 × dynamic; pass iff total > 80", "label")
    rect(L, 70, 780, 1460, 190, PALE["red"], RED)
    text(L, 95, 822, "Near-threshold cases intercepted by the strict gate", "label")
    cases=[("NSIBF", "76.8239", "failed"), ("PAI", "78.992", "failed"), ("TFAD", "79.769", "failed")]
    for i,(name,score,status) in enumerate(cases):
        x=125+i*465; rect(L,x,855,370,82,"#fff",RED,10,1.5); text(L,x+20,890,f"{name}  total {score}","label"); text(L,x+20,918,status+" (threshold 80)","small")
    text(L, 800, 1020, "Sources: leaderboard/public/benchmark.json · leaderboard/verify-scores.json · leaderboard/artifacts/release-20261208T035816Z/release-core-static-scores.json · verify_formal.py", "tiny", "middle")
    finish(L, OUT / "fig3_verify_pipeline.svg")
    (OUT / "fig3_verify_pipeline.mmd").write_text("""flowchart LR\n  P[Probe verification<br/>4 checks × 25] --> S[Core static score<br/>45% structure · 30% training · 25% loss] --> D[Formal dynamic verify<br/>SHA-256 bindings + execution] --> T{0.4 static + 0.6 dynamic > 80?}\n  T -->|pass| R[release]\n  T -->|fail| H[hold / repair] \n""", encoding="utf-8")


def render_fig4():
    w, h = 1600, 960
    L = svg_open(w, h, "Living benchmark governance", "Run, verify, publish, smoke-test, and rollback loop")
    text(L, 70, 62, "Living benchmark governance", "title")
    text(L, 70, 96, "A versioned release loop keeps public snapshots auditable and reversible", "small")
    steps=[("RUN", "Harness jobs + runtime/harness-workbench", "blue"), ("VERIFY", "probe / formal / benchmark checks", "purple"), ("VERSION", "catalog.toml + benchmark revision", "amber"), ("PUBLISH", "leaderboard/public + dist", "green"), ("SMOKE TEST", "HTTP + HTTPS hash parity", "teal"), ("ROLLBACK", "artifacts restore prior revision", "red")]
    x0,y,bw,bh,gap=70,190,220,150,40
    for i,(a,b,c) in enumerate(steps):
        x=x0+i*(bw+gap); rect(L,x,y,bw,bh,PALE[c],{"blue":BLUE,"purple":PURPLE,"amber":AMBER,"green":GREEN,"teal":TEAL,"red":RED}[c]); text(L,x+bw/2,y+50,a,"label","middle"); text(L,x+bw/2,y+94,b,"tiny","middle")
        if i<len(steps)-1: arrow(L,x+bw+4,y+bh/2,x+bw+gap-8,y+bh/2)
    arrow(L, 1270, 365, 1270, 480, True); arrow(L, 1270, 480, 1380, 480, True); arrow(L, 1380, 480, 1380, 270, True)
    text(L, 1375, 430, "close loop", "tiny", "middle")
    rect(L,70,500,700,210,PALE["gray"],LINE); text(L,95,540,"Distributed queues", "label"); text(L,95,584,"local runner queue", "small"); text(L,95,620,"peer-runner queue · GPU6–7", "small"); text(L,95,666,"Resource leases: method:* · environment:* · gpu:*", "tiny"); text(L,95,696,"job.heartbeat supervises active evaluations", "tiny")
    rect(L,820,500,710,210,PALE["red"],RED); text(L,845,540,"Release protection", "label"); text(L,845,584,"Empty or invalid outputs are held", "small"); text(L,845,620,"Unreviewed fallback: ARIMA / CBLOF / KNN", "small"); text(L,845,656,"Duplicate conflicts cancelled: AE / LOF / OCSVM", "small"); text(L,845,696,"Rollback point retained for each revision", "tiny")
    text(L,800,900,"Version identity: benchmark revision SHA-256 + retained rollback artifact", "small", "middle")
    text(L,800,930,"Sources: LiveLeaderBoard/pipeline · LiveLeaderBoard/catalog.toml · leaderboard/artifacts · leaderboard/public", "tiny", "middle")
    finish(L, OUT / "fig4_living_governance.svg")
    (OUT / "fig4_living_governance.mmd").write_text("""flowchart LR\n  R[RUN<br/>Harness jobs] --> V[VERIFY<br/>probe · formal · benchmark] --> C[VERSION<br/>catalog + revision] --> P[PUBLISH<br/>public + dist] --> S[SMOKE TEST<br/>HTTP/HTTPS hash parity] --> B[ROLLBACK<br/>restore prior artifact]\n  B -.-> C\n""", encoding="utf-8")


def benchmark_counts():
    data=json.loads((ROOT/"leaderboard/public/benchmark.json").read_text())
    by=defaultdict(set)
    schema=Counter()
    for row in data["results"]:
        by[row["method"]].add(row["dataset"]); schema[row["schema"]]+=1
    coverage=Counter(len(v) for v in by.values())
    return data, by, coverage, schema


def render_fig5():
    data, by, coverage, schema = benchmark_counts()
    w,h=1600,980; L=svg_open(w,h,"Benchmark data assets","Read-only recomputation from leaderboard/public/benchmark.json")
    text(L,70,62,"Benchmark data assets","title"); text(L,70,96,"Coverage and protocol distributions recomputed from 789 result rows","small")
    rect(L,70,150,700,600,"#fff",BLUE); text(L,100,195,"Dataset coverage per method","label"); text(L,100,228,"number of datasets with at least one result","tiny")
    bars=[("12",sum(1 for n in by.values() if len(n)==12), "HYDRA"),("≥9",sum(1 for n in by.values() if len(n)>=9),"31 methods"),("≤6",sum(1 for n in by.values() if len(n)<=6),"50 methods")]
    maxv=max(v for _,v,_ in bars); base=660; barx=210; bw=110
    for i,(lab,val,note) in enumerate(bars):
        x=barx+i*180; bh=int(320*val/maxv) if val else 0; rect(L,x,base-bh,bw,bh,PALE["blue"],BLUE,8,1.5); text(L,x+bw/2,base+34,lab,"label","middle"); text(L,x+bw/2,base-bh-18,str(val),"label","middle"); text(L,x+bw/2,base+66,note,"tiny","middle")
    text(L,100,720,f"12 datasets in catalog · {len(data['methods'])} methods", "tiny")
    rect(L,820,150,710,600,"#fff",TEAL); text(L,850,195,"Protocol distribution","label"); text(L,850,228,"schema field in each benchmark result","tiny")
    vals=[("naive",schema["naive"]),("mts",schema["mts"]),("zero_shot",schema["zero_shot"]),("all_in_one",schema["all_in_one"]),("zero_shot_cross_ds",schema["zero_shot_cross_ds"])]
    maxp=max(v for _,v in vals); y0=290
    for i,(lab,val) in enumerate(vals):
        yy=y0+i*72; text(L,850,yy+20,lab,"small"); rect(L,1080,yy,360,28,PALE["gray"],"none",6,0); rect(L,1080,yy,int(360*val/maxp),28,PALE["teal"],TEAL,6,0); text(L,1460,yy+21,str(val),"label","end")
    text(L,850,670,"Total result rows", "small"); text(L,850,710,str(len(data["results"])),"title")
    text(L,800,900,"Read-only source: leaderboard/public/benchmark.json (version 1, updated 2026-12-08)","small","middle")
    text(L,800,930,"Recompute with paper/figures/scripts/recompute_fig5.py", "tiny", "middle")
    finish(L, OUT / "fig5_data_assets.svg")
    (OUT / "fig5_data_assets.mmd").write_text("""flowchart TB\n  B[leaderboard/public/benchmark.json<br/>789 result rows · 81 methods · 12 datasets] --> C[Dataset coverage<br/>12: 1 HYDRA · ≥9: 31 · ≤6: 50]\n  B --> P[Protocol distribution<br/>naive 375 · mts 212 · zero_shot 102<br/>all_in_one 99 · zero_shot_cross_ds 1]\n""", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"scripts").mkdir(parents=True, exist_ok=True)
    render_fig1(); render_fig2(); render_fig3(); render_fig4(); render_fig5()


if __name__ == "__main__":
    main()
