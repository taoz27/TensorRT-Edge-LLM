#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Build the Qwen-Drive latency profiling report (self-contained HTML).

The data directory must hold the artefacts produced by the run_* and parse_* steps:

    l1_{planner,perception}_analysis.json   analyze_nsys.py
    l1_{planner,perception}_profile.json    run_l1_*_full.sh (cudaEvent stage timing)
    l2_{planner,perception}_profile.json    run_l2_*.sh
    l2_categorized.json                     parse_l2.py
    l3_parsed.json                          parse_l3.py

Kernel-family splits, stage splits and the L3 timing table are quoted verbatim from
the 2026-11-10 thor703 run; they are conclusions, not derived series. Re-measuring
on another device means updating FAM / STAGE / L3_META / L3_TIME as well.
"""
import argparse
import html
import json
import os
import re

_parser = argparse.ArgumentParser(
    description="Build the Qwen-Drive latency profiling report.")
_parser.add_argument("--data-dir",
                     required=True,
                     help="directory holding the L1/L2/L3 JSON artefacts")
_parser.add_argument(
    "-o",
    "--output",
    help=
    "HTML output path (default: <data-dir>/qwen-drive-latency-profiling-report.html)"
)
_args = _parser.parse_args()

D = _args.data_dir
OUT = _args.output or os.path.join(D,
                                   "qwen-drive-latency-profiling-report.html")

L1 = {
    c: json.load(open(f"{D}/l1_{c}_analysis.json"))
    for c in ("planner", "perception")
}
L2 = json.load(open(f"{D}/l2_categorized.json"))
L3 = json.load(open(f"{D}/l3_parsed.json"))
P1 = {
    c: json.load(open(f"{D}/l1_{c}_profile.json"))
    for c in ("planner", "perception")
}
P2 = {
    c: json.load(open(f"{D}/l2_{c}_profile.json"))
    for c in ("planner", "perception")
}

# Kernel-family split measured by SQL over the nsys sqlite (query in appendix B.2).
FAM = {
    "planner":
    [("Myelin 融合算子 (__myl_*)", 3410, 1146.70, "#2c5282"),
     ("TF32 GEMM (sm80_xmma_gemm_f32f32_tf32f32)", 640, 565.35, "#c53030"),
     ("cutlass GEMM (bf16 + tf32)", 1040, 67.26, "#2f855a"),
     ("Myelin Fc (小 GEMM)", 350, 27.86, "#805ad5"),
     ("其它 (RoPE 初始化 / gatherPagedKV / bf16 xmma)", 39, 4.24, "#a0aec0")],
    "perception": [("Myelin 融合算子 (__myl_*)", 407, 946.38, "#2c5282"),
                   ("Conv3D implicit_gemm (bf16)", 85, 115.82, "#2f855a"),
                   ("自定义 voxelPoolKernel", 1, 97.30, "#c53030"),
                   ("cutlass GEMM", 39, 8.58, "#805ad5"),
                   ("其它", 32, 0.72, "#a0aec0")],
}
STAGE = {
    "planner": [("vision_encoder", 100.64), ("llm_prefill (3149 tok)", 255.07),
                ("action_inference (10 步去噪)", 1836.85)],
    "perception": [("vision_encoder", 129.60),
                   ("llm_prefill (3658 tok)", 301.24),
                   ("llm_generation (7 tok)", 147.97),
                   ("perception_inference", 1293.37)],
}
L3_META = {
    "planner_bigfuse": ("adaLN / Norm 融合体", "planner"),
    "cast": ("布局变换 Slice/Transpose/Cast", "planner"),
    "xmma_tf32": ("TF32 GEMM", "planner"),
    "softmax": ("Attention Softmax", "planner"),
    "bf16gemm": ("cutlass bf16 GEMM", "planner"),
    "gatherkv": ("自研 gatherPagedKV", "planner"),
    "percep_divmul": ("注意力加权 Mul/Sum 归约", "perception"),
    "percep_reshslic": ("多相机布局重排", "perception"),
    "voxelpool": ("自研 voxelPoolKernel", "perception"),
    "percep_grid": ("GridSample 可变形采样", "perception"),
    "percep_gemm": ("Conv3D implicit_gemm bf16", "perception"),
    "percep_gath": ("Gather+Concat+Cast", "perception"),
    "percep_reshmean": ("Reshape+Mean 归约", "perception"),
}
L3_TIME = {
    "planner_bigfuse": (613.59, 240),
    "cast": (189.90, 240),
    "xmma_tf32": (565.35, 640),
    "softmax": (65.64, 310),
    "bf16gemm": (30.77, 640),
    "gatherkv": (3.95, 8),
    "percep_divmul": (553.96, 6),
    "percep_reshslic": (175.69, 6),
    "voxelpool": (97.30, 1),
    "percep_grid": (56.63, 6),
    "percep_gemm": (103.28, 67),
    "percep_gath": (29.51, 5),
    "percep_reshmean": (22.36, 6),
}


def esc(s):
    return html.escape(str(s))


def num(x, n=1):
    return f"{x:,.{n}f}"


def bar(rows, width=780, label_w=260, maxv=None, unit="ms", color="#2b6cb0"):
    maxv = maxv or max(r[1] for r in rows)
    h, gap = 26, 8
    H = len(rows) * (h + gap) + 6
    o = [f'<svg viewBox="0 0 {width} {H}" class="chart">']
    for i, r in enumerate(rows):
        label, v = r[0], r[1]
        sub = r[2] if len(r) > 2 else ""
        y = i * (h + gap)
        bw = max(2, (v / maxv) * (width - label_w - 170))
        o.append(f'<text x="0" y="{y + 17}" class="lbl">{esc(label)}</text>')
        o.append(
            f'<rect x="{label_w}" y="{y + 4}" width="{bw:.1f}" height="{h - 8}" rx="3" fill="{color}" opacity="0.85"/>'
        )
        o.append(
            f'<text x="{label_w + bw + 8:.1f}" y="{y + 17}" class="val">{num(v)}{unit}{("  " + sub) if sub else ""}</text>'
        )
    o.append("</svg>")
    return "".join(o)


def spark(bins, width=1100, height=64, color="#2b6cb0"):
    n = len(bins)
    bw = width / n
    o = [
        f'<svg viewBox="0 0 {width} {height}" class="chart spark" preserveAspectRatio="none">'
    ]
    o.append(
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#f7fafc"/>'
    )
    for i, v in enumerate(bins):
        h = max(0.5, v / 100 * (height - 4))
        o.append(
            f'<rect x="{i * bw:.2f}" y="{height - h:.2f}" width="{max(bw - 0.4, 0.6):.2f}" height="{h:.2f}" fill="{color}"/>'
        )
    o.append("</svg>")
    return "".join(o)


def timeline(win_ms, segs, gaps, width=1100, height=56):
    sc = width / win_ms
    o = [f'<svg viewBox="0 0 {width} {height}" class="chart">']
    o.append(
        f'<rect x="0" y="16" width="{width}" height="22" fill="#edf2f7" stroke="#cbd5e0"/>'
    )
    for t, d in segs:
        o.append(
            f'<rect x="{t * sc:.2f}" y="16" width="{max(d * sc, 0.8):.2f}" height="22" fill="#2c5282"/>'
        )
    for t, d in gaps:
        o.append(
            f'<rect x="{t * sc:.2f}" y="16" width="{max(d * sc, 0.8):.2f}" height="22" fill="#e53e3e"/>'
        )
    for f in (0, .25, .5, .75, 1):
        x = f * width
        o.append(
            f'<line x1="{x:.1f}" y1="38" x2="{x:.1f}" y2="44" stroke="#a0aec0"/>'
        )
        o.append(
            f'<text x="{min(x, width - 44):.1f}" y="54" class="lbl">{num(f * win_ms, 0)} ms</text>'
        )
    o.append("</svg>")
    return "".join(o)


def twidth(lab):
    # 11px monospace: CJK glyphs are full-width, ASCII about 0.6em
    return sum(11.0 if ord(ch) > 0x2E80 else 6.6 for ch in lab) + 14


def quad(points, width=960, height=470):
    pad = 64
    W, H = width, height
    sx = lambda v: pad + v / 100 * (W - pad - 30)
    sy = lambda v: H - pad - v / 100 * (H - pad - 30)
    o = [f'<svg viewBox="0 0 {W} {H}" class="chart">']
    o.append(
        f'<rect x="{pad}" y="28" width="{W-pad-30}" height="{H-pad-28}" fill="#fbfcfe" stroke="#cbd5e0"/>'
    )
    for v in (25, 50, 75, 100):
        o.append(
            f'<line x1="{sx(v)}" y1="28" x2="{sx(v)}" y2="{H-pad}" stroke="#e2e8f0" stroke-dasharray="3 3"/>'
        )
        o.append(
            f'<line x1="{pad}" y1="{sy(v)}" x2="{W-30}" y2="{sy(v)}" stroke="#e2e8f0" stroke-dasharray="3 3"/>'
        )
        o.append(
            f'<text x="{sx(v)}" y="{H-pad+16}" class="lbl" text-anchor="middle">{v}%</text>'
        )
        o.append(
            f'<text x="{pad-8}" y="{sy(v)+4}" class="lbl" text-anchor="end">{v}%</text>'
        )
    o.append(
        f'<text x="{W/2}" y="{H-10}" class="axl" text-anchor="middle">Compute Memory Pipeline 吞吐 (%)  →  LSU / 访存压力</text>'
    )
    o.append(
        f'<text x="14" y="{H/2}" class="axl" text-anchor="middle" transform="rotate(-90 14 {H/2})">SM Throughput (%)  →  计算压力</text>'
    )
    o.append(
        f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(100)}" y2="{sy(100)}" stroke="#cbd5e0" stroke-dasharray="6 4"/>'
    )
    placed = []
    for x, y, r, lab, col in points:
        o.append(
            f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="{r}" fill="{col}" opacity="0.5" stroke="{col}"/>'
        )
    for x, y, r, lab, col in sorted(points, key=lambda p: sy(p[1])):
        tw = twidth(lab)
        right = sx(x) + r + 5 + tw <= W - 6
        px = sx(x) + r + 5 if right else sx(x) - r - 5 - tw
        anchor = "start" if right else "end"
        base = sy(y) + 4
        chosen = None
        for d in (0, 14, -14, 28, -28, 42, -42, 56, -56):
            py = base + d
            if py < 34 or py > H - pad - 4:
                continue
            if all(
                    abs(py -
                        qy) >= 13 or (px + tw + 4 < qx or qx + qw + 4 < px)
                    for qx, qy, qw in placed):
                chosen = py
                break
        if chosen is None:
            chosen = min(max(base, 34), H - pad - 4)
        placed.append((px, chosen, tw))
        o.append(
            f'<text x="{px:.1f}" y="{chosen:.1f}" class="plbl" text-anchor="{anchor}">{esc(lab)}</text>'
        )
    o.append(f'<text x="{sx(88)}" y="{sy(97)}" class="zone">计算受限</text>')
    o.append(f'<text x="{sx(66)}" y="{sy(6)}" class="zone">访存受限</text>')
    o.append(f'<text x="{sx(4)}" y="{sy(6)}" class="zone">延迟受限</text>')
    o.append("</svg>")
    return "".join(o)


def kernel_rows(tag):
    out = []
    for r in L3[tag]["rows"]:
        dur = float(r["gpu__time_duration.sum"]) / 1e6
        l2 = float(r["lts__t_bytes.sum"]) / 1e6
        out.append(
            dict(
                name=r["Kernel Name"],
                dur=dur,
                sm=float(
                    r["sm__throughput.avg.pct_of_peak_sustained_elapsed"]),
                mem=float(r[
                    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"]
                          ),
                occ=float(
                    r["sm__warps_active.avg.pct_of_peak_sustained_active"]),
                ten=float(r[
                    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"]
                          ),
                fma=float(r[
                    "smsp__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed"]
                          ),
                l2=l2,
                gbps=l2 / dur,
                grid=r["Grid Size"],
                blk=r["Block Size"],
                regs=r["launch__registers_per_thread"],
                waves=float(
                    str(r["launch__waves_per_multiprocessor"]).replace(
                        ",", "") or 0)))
    return out


L3ROWS = {t: max(kernel_rows(t), key=lambda r: r["dur"]) for t in L3}


def sig(name):
    s = re.sub(r"_0x[0-9a-f]+", "", name)
    s = re.sub(r"_myl0_\d+$", "", s)
    s = re.sub(r"(_tensorop.*|_\d+_\d+)$", "", s)
    return s


L2SIG = {}
for comp in L2:
    agg = {}
    for r in L2[comp]["rows"]:
        k = sig(r["name"])
        a = agg.setdefault(k, dict(ms=0.0, n=0))
        a["ms"] += r["time"]
        a["n"] += 1
    L2SIG[comp] = sorted(agg.items(), key=lambda kv: -kv[1]["ms"])

TOT = {c: sum(v for _, v in STAGE[c]) for c in STAGE}

# ---------------------------------------------------------------- html assembly
CSS = """
:root{--ink:#1a202c;--mut:#5a6b7d;--line:#dbe3ec;--bg:#f5f8fb;--card:#fff;--acc:#2b6cb0;--red:#c53030;--grn:#2f855a;--amb:#b7791f}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.7 -apple-system,"Segoe UI","Noto Sans SC",Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:0 28px 90px}
header{background:linear-gradient(135deg,#16243a 0%,#22456e 55%,#2b6cb0 100%);color:#fff;padding:52px 0 40px;margin-bottom:30px}
header .wrap{padding-bottom:0}
header h1{margin:0 0 8px;font-size:31px;letter-spacing:.4px;font-weight:650}
header .sub{color:#c3d7ee;font-size:15px}
header .meta{margin-top:20px;display:flex;flex-wrap:wrap;gap:10px}
header .meta span{background:rgba(255,255,255,.13);border:1px solid rgba(255,255,255,.22);border-radius:5px;padding:4px 11px;font-size:12.5px;font-family:ui-monospace,Menlo,Consolas,monospace}
h2{font-size:22px;margin:50px 0 14px;padding-left:13px;border-left:5px solid var(--acc);letter-spacing:.2px}
h3{font-size:17px;margin:30px 0 10px;color:#1c3557}
h4{font-size:15px;margin:22px 0 8px;color:#2d4a6b}
p{margin:9px 0}
code{background:#eef2f7;border:1px solid #e0e7ef;border-radius:3px;padding:1px 5px;font:12.5px/1.5 ui-monospace,Menlo,Consolas,monospace;color:#1f3a5f;word-break:break-all}
pre{background:#16233a;color:#dbe7f5;border-radius:7px;padding:14px 16px;overflow-x:auto;font:12.5px/1.65 ui-monospace,Menlo,Consolas,monospace}
pre code{background:none;border:0;color:inherit;padding:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:9px;padding:18px 20px;margin:16px 0;box-shadow:0 1px 2px rgba(22,40,66,.04)}
.grid{display:grid;gap:14px}
.g2{grid-template-columns:repeat(2,1fr)}
.g3{grid-template-columns:repeat(3,1fr)}
.g4{grid-template-columns:repeat(4,1fr)}
@media(max-width:900px){.g2,.g3,.g4{grid-template-columns:1fr}}
.kpi{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--acc);border-radius:8px;padding:14px 16px}
.kpi .n{font-size:26px;font-weight:660;letter-spacing:-.5px;line-height:1.2}
.kpi .t{font-size:12.5px;color:var(--mut);margin-top:2px}
.kpi .s{font-size:11.5px;color:#8b9bb0;margin-top:6px;font-family:ui-monospace,monospace}
table.data{width:100%;max-width:100%;border-collapse:collapse;font-size:12.8px;margin:8px 0;background:#fff}
table.data th{background:#eaf0f7;text-align:left;padding:7px 9px;border-bottom:2px solid #cbd8e6;font-weight:600}
table.data td{padding:5px 9px;border-bottom:1px solid #eef2f7;vertical-align:top;overflow-wrap:anywhere;word-break:break-word}
table.data tr:nth-child(even) td{background:#fafcfe}
table.data td.n,table.data th.n{text-align:right;font-family:ui-monospace,Menlo,Consolas,monospace}
.grid>*{min-width:0}
.card{overflow-x:auto}
.ten{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11.8px}
.tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:10px;font-weight:600;white-space:nowrap}
.t-yes{background:#fde8e8;color:#9b2c2c}
.t-no{background:#e6f4ea;color:#22633f}
.t-part{background:#fef3d7;color:#8a5a00}
.t-na{background:#e9edf2;color:#5a6b7d}
.src{display:inline-block;font:10.5px ui-monospace,monospace;color:#2b6cb0;background:#e8f0fa;border:1px solid #cfe0f4;border-radius:3px;padding:0 4px;text-decoration:none;vertical-align:super;line-height:1.3}
.src:hover{background:#d7e6f8}
.chart{width:100%;height:auto;display:block;margin:6px 0}
.chart .lbl{font:11px ui-monospace,Menlo,monospace;fill:#4a5b6e}
.chart .val{font:11.5px ui-monospace,Menlo,monospace;fill:#1a202c}
.chart .axl{font:11.5px ui-monospace,Menlo,monospace;fill:#4a5b6e}
.chart .plbl{font:11px ui-monospace,Menlo,monospace;fill:#1a202c}
.chart .zone{font:12px sans-serif;fill:#a0aec0;font-style:italic}
.spark{height:64px}
.note{border-left:4px solid var(--amb);background:#fffaf0;padding:11px 15px;border-radius:0 6px 6px 0;margin:14px 0;font-size:13.5px}
.warn{border-left:4px solid var(--red);background:#fff5f5;padding:11px 15px;border-radius:0 6px 6px 0;margin:14px 0;font-size:13.5px}
.ok{border-left:4px solid var(--grn);background:#f0fbf4;padding:11px 15px;border-radius:0 6px 6px 0;margin:14px 0;font-size:13.5px}
.toc{background:#fff;border:1px solid var(--line);border-radius:9px;padding:16px 22px;columns:2;column-gap:36px;font-size:13.5px}
.toc a{color:#22456e;text-decoration:none;display:block;padding:3px 0;border-bottom:1px dotted #e3eaf2}
.toc a:hover{color:var(--acc)}
.legend{font-size:12px;color:var(--mut);margin:6px 0}
.legend i{display:inline-block;width:11px;height:11px;border-radius:2px;margin:0 5px 0 14px;vertical-align:middle}
ul,ol{margin:8px 0 8px 22px;padding:0}
li{margin:4px 0}
.verdict{font-size:13px;color:#33475e;background:#f7fafc;border:1px solid #e2e8f0;border-radius:6px;padding:10px 14px;margin:8px 0}
hr{border:0;border-top:1px solid var(--line);margin:34px 0}
footer{color:var(--mut);font-size:12px;text-align:center;margin-top:50px}
"""

HEADER = """
<header><div class="wrap">
<h1>Qwen-Drive 板端推理延迟剖析报告</h1>
<div class="sub">Planner（32 层 DiT × 10 步去噪）与 Perception（融合单引擎）· 三层漏斗实测：nsys 时间轴 → TensorRT 逐层归因 → ncu 硬件计数器</div>
<div class="meta">
<span>设备 thor703 · DRIVE AGX Thor (GB10B, sm_100a)</span>
<span>日期 2026-11-10</span>
<span>TensorRT 10.13.1</span>
<span>CUDA 12.8</span>
<span>nsys 2025.3.3</span>
<span>ncu 2025.1.1</span>
<span>commit 53f51a6</span>
</div></div></header>
"""

TOC = """
<div class="card"><div class="toc">
<a href="#s0">0 · 执行摘要与结论</a>
<a href="#s1">1 · 数据来源与可溯源方法</a>
<a href="#s2">2 · 基线：一次请求的时间构成</a>
<a href="#s3">3 · L1：nsys 时间轴与 GPU 利用率</a>
<a href="#s4">4 · L2：TensorRT 逐层归因</a>
<a href="#s5">5 · L3：ncu kernel 级证据</a>
<a href="#s6">6 · 假设 H1–H8 判定</a>
<a href="#s7">7 · 优化建议与优先级</a>
<a href="#s8">8 · 附录：复现命令 / 代码改动 / 原始文件</a>
</div></div>
"""

# ------------------------------------------------------------------ section 0
sec0 = """
<h2 id="s0">0 · 执行摘要与结论</h2>

<div class="grid g4">
<div class="kpi"><div class="n">2 192.6<span style="font-size:14px"> ms</span></div><div class="t">Planner 单请求总耗时</div><div class="s">其中采样阶段 1 836.9 ms</div></div>
<div class="kpi" style="border-left-color:#c53030"><div class="n">565.4<span style="font-size:14px"> ms</span></div><div class="t">Planner 的 TF32 GEMM</div><div class="s">占采样阶段 30.8%，640 次发射</div></div>
<div class="kpi"><div class="n">1 872.2<span style="font-size:14px"> ms</span></div><div class="t">Perception 单请求总耗时</div><div class="s">其中感知引擎 1 293.4 ms</div></div>
<div class="kpi" style="border-left-color:#c53030"><div class="n">557.3<span style="font-size:14px"> ms</span></div><div class="t">Perception 单一融合算子族</div><div class="s">6 个层，占感知层耗时 48.0%</div></div>
</div>

<h3>0.1 十条结论</h3>
<ol>
<li><b>卡顿不是"GPU 空闲"造成的。</b>Planner 采样窗口内 GPU busy <b>97.45%</b>、Perception <b>87.15%</b>；≥0.5 ms 的启动空隙在 Planner 只占 21.1 ms（1.1%）。"launch 开销 / 同步等待"不是主因（H3 否定）。<a class="src" href="#src-l1">S2</a></li>
<li><b>但 GPU 处在"占满 SM、算不动"的状态。</b>Planner 全程 <code>SMs Active 92.4%</code> 而 <code>SM Issue 仅 22.0%</code>、<code>Tensor Active 仅 7.6%</code>；Perception 分别是 87.2% / 30.0% / 6.3%。说明 SM 被大量访存受限的逐元素 kernel 长期占据，张量核几乎闲置。<a class="src" href="#src-l1">S3</a></li>
<li><b>Planner 的第一杀手是"本该 bf16 却跑成 TF32"的 GEMM。</b><code>sm80_xmma_gemm_f32f32_tf32f32_f32</code> 以 640 次发射吃掉 <b>565.4 ms（30.8%）</b>；ncu 实测张量管线 21.8–23.7%、占用率仅 15–16%、grid 只有 32 或 1040 个 CTA。<a class="src" href="#src-s5">S5</a></li>
<li><b>Planner 的第二杀手是 adaLN/Norm 的点式融合体。</b><code>__myl_AddSqrtDivMul...TranSlic...</code> 240 次发射合计 <b>613.6 ms（33.0%）</b>，单次 2.54 ms，ncu 显示 <code>Compute Memory Pipeline 69.3%</code>、张量管线 0%、实测 L2 请求带宽 <b>443 GB/s</b>——纯数据搬运型 kernel。<a class="src" href="#src-s5">S5</a></li>
<li><b>Attention 确实被拆成了原语（H1 成立）。</b>Planner 每步有 31 个独立 softmax kernel（共 310 次），单次仅 0.206 ms、grid 800 个 CTA；同时 step 之间、层之间没有融合 attention 插件。<a class="src" href="#src-s4">S4</a><a class="src" href="#src-s5">S5</a></li>
<li><b>Perception 的瓶颈不是 3D 卷积（H5 否定）。</b>Conv3D 的 <code>implicit_gemm</code> 只占 9.9%（115.8 ms），而且它是全场唯一"跑得好"的算子：SM 80.5%、张量管线 75.1%。真正吃掉 48.0% 的是 6 个巨型融合 kernel。<a class="src" href="#src-l1">S2</a><a class="src" href="#src-s5">S5</a></li>
<li><b>Perception 存在 158 ms 的 CPU 前置区。</b>窗口开始到第一个 kernel 之间有 <b>158.4 ms</b> 空白，期间只有 21 次 memcpy（合计 1.5 ms / 186 MB）——即 15 组输入绑定的<b>主机侧装载</b>，占感知阶段的 11.8%。<a class="src" href="#src-l1">S2</a></li>
<li><b>voxelPool 与 GridSample 是典型的"低效但小比例"算子。</b>voxelPool 97.3 ms（8.3%），占用率 99.7% 但 SM 仅 18.2%、L2 带宽 105 GB/s；GridSample 的 <code>Compute Memory Pipeline</code> 达 <b>99.1%</b>，是全场唯一被 LSU 打满的 kernel。<a class="src" href="#src-s5">S5</a></li>
<li><b>三套测量互相校验通过。</b>cudaEvent 阶段计时 vs nsys 窗口差 1.2%（planner）/ 3.7%（perception）；TRT 逐层求和 vs nsys kernel busy 差 0.47% / 0.58%。数据可信。<a class="src" href="#src-xcheck">S1·S2·S4</a></li>
<li><b>最优投入产出比：把 TF32 GEMM 变成 bf16 + 消除 adaLN 的额外读写。</b>合计覆盖 Planner 采样阶段 63.8%、Perception 层耗时 48.0%，且都不需要改模型结构。<a class="src" href="#s7">§7</a></li>
</ol>

<div class="warn"><b>必须先读的两条测量约束。</b>
① Thor (GB10B) 上 <code>dram__*</code> 计数器不可用（ncu 报 "invalid or don't have suffixes"），因此本报告的"带宽"一律是 <b>L2 请求字节 / kernel 时长</b>，是数据搬运量的下界，不等于 HBM 流量；
② L1 的 nsys 采集用 <code>--warmup 0</code> 换取干净窗口，冷启动效应落在窗口内，<b>绝对耗时请以 §2 的 cudaEvent 数字为准</b>，L1 只用于看结构与比例。</div>
"""

# ------------------------------------------------------------------ section 1
sec1 = """
<h2 id="s1">1 · 数据来源与可溯源方法</h2>

<p>报告里每个数字都来自下表七类来源之一，正文用上标徽标标注（如 <a class="src" href="#src-l1">S2</a>）。原始产物全部保留在板端 profiling 输出目录（<code>$QD_PROF_DIR</code>），清单见 §8.4，复现命令见 §8.1。</p>

<table class="data" id="src-tools">
<thead><tr><th>编号</th><th>来源工具 / 机制</th><th>版本</th><th>它回答什么</th><th>原始产物</th></tr></thead>
<tbody>
<tr><td><b>S1</b></td><td>Runtime 内置 CUDA Event 阶段计时（<code>--dumpProfile</code>）</td><td>仓库 <code>cpp/profiling/timer.h</code></td><td>每个 stage 的 GPU 墙钟耗时（性能基准）</td><td><code>l2_*/profile.json</code></td></tr>
<tr id="src-l1"><td><b>S2</b></td><td>Nsight Systems 时间轴（NVTX 窗口 + CUPTI kernel/memcpy 活动）</td><td>2025.3.3</td><td>kernel 级时间线、空隙、拷贝、每步结构</td><td><code>l1_*/nsys_*.sqlite</code>、<code>analysis.json</code></td></tr>
<tr><td><b>S3</b></td><td>Nsight Systems GPU Metrics 采样（<code>--gpu-metrics-devices=0</code>）</td><td>同上</td><td>SM Issue / SMs Active / Tensor Active / 时钟</td><td><code>analysis.json → gpu_metrics</code></td></tr>
<tr id="src-s4"><td><b>S4</b></td><td>TensorRT <code>IProfiler</code>（仓库 <code>LayerProfiler</code> 单例）</td><td>TRT 10.13.1</td><td>引擎内逐层耗时归因</td><td><code>l2_*/profile.json.layer.txt</code></td></tr>
<tr id="src-s5"><td><b>S5</b></td><td>Nsight Compute 逐 kernel 硬件计数器</td><td>2025.1.1</td><td>吞吐/占用率/张量管线/L2 字节</td><td><code>l3_*/ncu_*.csv</code></td></tr>
<tr><td><b>S6</b></td><td>Runtime 日志与 engine 配置</td><td>—</td><td>shape、精度、token 数、显存峰值</td><td><code>*/run.log</code>、<code>config.json</code></td></tr>
<tr id="src-s7"><td><b>S7</b></td><td>源码静态阅读</td><td>commit 53f51a6</td><td>机制解释（为什么这样测/这样开销）</td><td>行号见正文链接</td></tr>
</tbody></table>

<h3 id="src-xcheck">1.1 交叉校验：三套独立机制互相印证</h3>
<table class="data">
<thead><tr><th>对象</th><th class="n">机制 A</th><th class="n">机制 B</th><th class="n">偏差</th><th>结论</th></tr></thead>
<tbody>
<tr><td>Planner 采样阶段</td><td class="n">cudaEvent 1 836.85 ms <span class="src">S1</span></td><td class="n">nsys NVTX 窗口 1 858.89 ms <span class="src">S2</span></td><td class="n">+1.20%</td><td>nsys 采样开销 + 冷启动，方向合理</td></tr>
<tr><td>Perception 阶段</td><td class="n">cudaEvent 1 293.37 ms <span class="src">S1</span></td><td class="n">nsys NVTX 窗口 1 341.16 ms <span class="src">S2</span></td><td class="n">+3.69%</td><td>同上；且 L1 为 warmup=0</td></tr>
<tr><td>Planner 层耗时求和</td><td class="n">TRT IProfiler 1 819.84 ms <span class="src">S4</span></td><td class="n">nsys kernel busy 1 811.42 ms <span class="src">S2</span></td><td class="n">+0.47%</td><td>逐层表覆盖了几乎全部 GPU 时间</td></tr>
<tr><td>Perception 层耗时求和</td><td class="n">TRT IProfiler 1 162.04 ms <span class="src">S4</span></td><td class="n">nsys kernel busy 1 168.80 ms <span class="src">S2</span></td><td class="n">−0.58%</td><td>同上</td></tr>
<tr><td>单个 kernel 时长（例）</td><td class="n">nsys 0.781 ms <span class="src">S2</span></td><td class="n">ncu 0.773 ms <span class="src">S5</span></td><td class="n">−1.0%</td><td>replay 与真实运行的差异在 1% 内</td></tr>
</tbody></table>
<p class="legend">结论：三套机制在同一数量级上互相吻合，可以放心用 nsys 讲"结构与比例"、用 cudaEvent 讲"绝对耗时"、用 ncu 讲"为什么慢"。</p>

<h3>1.2 为什么必须三层，而不是只用一种</h3>
<table class="data">
<thead><tr><th>问题</th><th>只看 nsys</th><th>只看 TRT 逐层</th><th>只用 ncu</th></tr></thead>
<tbody>
<tr><td>哪一层慢（模型语义）</td><td class="t-na">kernel 名与模型语义脱节</td><td class="t-no">✔ 直接给层名与耗时</td><td class="t-na">只跑单 kernel，看不到全景</td></tr>
<tr><td>调用之间有没有空隙</td><td class="t-no">✔ 时间轴可见</td><td class="t-yes">✘ 分母就是层耗时之和</td><td class="t-na">完全不可见</td></tr>
<tr><td>为什么慢（算力/带宽/占用）</td><td class="t-na">只有整卡利用率</td><td class="t-yes">✘ 不含 dtype 与硬件指标</td><td class="t-no">✔ 硬件计数器</td></tr>
<tr><td>是否跑在 fp32/TF32 上</td><td class="t-part">kernel 名可推断（弱）</td><td class="t-yes">✘ 无 dtype 信息</td><td class="t-no">✔ 张量管线 / FMA 管线</td></tr>
</tbody></table>
<p>这正是 <a href="file:///home/apal/ssd2t/zhaotao/code/driveos-llm/docs/qwen-drive-analysis/performance/03-profiling-toolchain-and-execution-plan.md">03 文档</a> 选定"三层漏斗"的原因；本次实测把该方案完整跑通。</p>

<h3>1.3 平台与工具限制（影响结论边界）</h3>
<table class="data">
<thead><tr><th>限制</th><th>证据</th><th>对结论的影响</th></tr></thead>
<tbody>
<tr><td>Thor 上 <code>dram__bytes</code> 等 DRAM 计数器不存在</td><td><code>ncu --query-metrics-mode suffix --metrics dram__bytes</code> → <i>The below metrics are either invalid or don't have suffixes</i></td><td>带宽只能用 <code>lts__t_bytes</code>（L2 请求字节）表达，是"搬运量"而非"HBM 流量"</td></tr>
<tr><td>板端 trtexec 全是 TRT 10.10 且静态链接</td><td><code>ldd</code> 无 <code>libnvinfer</code>；4 个 trtexec 均输出 <code>TensorRT v101010</code></td><td>无法用 trtexec 做逐层，改装仓库 <code>LayerProfiler</code>（S4）</td></tr>
<tr><td><code>LayerProfiler</code> 是单例、单一层序列</td><td><code>cpp/profiling/layerProfiler.cpp</code> 只有一份 <code>mLayers</code></td><td>两个引擎不能同时接线，否则一致性报错；本次按组件分进程采集</td></tr>
<tr><td>Myelin 把整段子图融合成一个 kernel</td><td>层名为算子序列，如 <code>__myl_AddSqrtDivMul...TranSlic...</code></td><td>层名只能"按算子序列猜语义"，不能当作引擎元数据</td></tr>
</tbody></table>
"""

# ------------------------------------------------------------------ section 2
stage_rows = ""
for c, label in (("planner", "Planner"), ("perception", "Perception")):
    for name, ms in STAGE[c]:
        stage_rows += (
            f'<tr><td>{label}</td><td>{esc(name)}</td><td class="n">{num(ms,2)}</td>'
            f'<td class="n">{num(100*ms/TOT[c],1)}%</td></tr>')
    stage_rows += (
        f'<tr style="font-weight:600;background:#eef4fa"><td>{label}</td><td>合计（单请求）</td>'
        f'<td class="n">{num(TOT[c],2)}</td><td class="n">100.0%</td></tr>')

sec2 = f"""
<h2 id="s2">2 · 基线：一次请求的时间构成</h2>
<p>基准数据取独立运行（<b>不挂 nsys / ncu</b>，<code>--warmup 3</code>）的 <code>--dumpProfile</code> 输出。这是后续所有优化的对照口径。<a class="src" href="#src-tools">S1</a></p>

<table class="data">
<thead><tr><th>组件</th><th>Stage（<code>metrics::StageNames</code>）</th><th class="n">耗时 (ms)</th><th class="n">占比</th></tr></thead>
<tbody>{stage_rows}</tbody></table>

<div class="grid g2">
<div class="card"><h4>Planner 阶段构成</h4>
{bar([(n, v) for n, v in STAGE["planner"]], unit=" ms")}
<p class="legend">ViT 与 LLM prefill 是"一次场景编码"，<b>10 步去噪循环</b>才是主要成本。注意 prefill 的 3 149 token 只花 255 ms，而 10 步去噪花 1 837 ms——后者每步有效算力极低（见 §5）。</p></div>
<div class="card"><h4>Perception 阶段构成</h4>
{bar([(n, v) for n, v in STAGE["perception"]], unit=" ms", color="#2f855a")}
<p class="legend">感知引擎单次 <code>enqueueV3</code> 就占 1 293 ms。前面还有 579 ms 的 LLM 侧工作（ViT + prefill + 7 token 生成）。</p></div>
</div>

<div class="note"><b>口径说明。</b>这些数字是 CUDA Event 包在 stage 外围测得的 GPU 时间，<b>包含</b>该 stage 内所有 kernel 与其间空隙，<b>不包含</b>相邻 stage。nsys 报告里 <code>--warmup 0</code> 得到的 1 858.9 / 1 341.2 ms 偏高 1.2% / 3.7%，属正常采样扰动。</div>

<h3>2.1 显存峰值（同一次运行）</h3>
<table class="data">
<thead><tr><th>组件</th><th class="n">peak GPU (MB)</th><th class="n">peak CPU (MB)</th><th>备注</th></tr></thead>
<tbody>
<tr><td>Planner 三引擎</td><td class="n">{num(P2["planner"]["peak_gpu_memory_mb"],0)}</td><td class="n">{num(P2["planner"]["peak_cpu_memory_mb"],0)}</td><td>llm(fp8)+visual(fp8)+action(bf16)</td></tr>
<tr><td>Perception 融合引擎</td><td class="n">{num(P2["perception"]["peak_gpu_memory_mb"],0)}</td><td class="n">{num(P2["perception"]["peak_cpu_memory_mb"],0)}</td><td>四头融合单引擎</td></tr>
</tbody></table>
"""

# ------------------------------------------------------------------ section 3
pl, pe = L1["planner"], L1["perception"]
pl_gap_rows = "".join(
    f'<tr><td class="n">{num(g["t_ms"],3)}</td><td class="n">{num(g["gap_ms"],3)}</td>'
    f'<td class="ten">{esc((g["before"] or "（窗口起始）")[:58])}</td><td class="ten">{esc((g["after"] or "（窗口结束）")[:58])}</td></tr>'
    for g in pl["gaps"]["top"])
pe_gap_rows = "".join(
    f'<tr><td class="n">{num(g["t_ms"],3)}</td><td class="n">{num(g["gap_ms"],3)}</td>'
    f'<td class="ten">{esc((g["before"] or "（窗口起始，无 kernel）")[:46])}</td><td class="ten">{esc((g["after"] or "（窗口结束）")[:52])}</td></tr>'
    for g in pe["gaps"]["top"])

pl_myelin = [(r["t_ms"], r["dur_ms"]) for r in pl["inner_ranges_list"]
             if r["name"] == "myelinGraphExecute"]
pl_gaps = [(g["t_ms"], g["gap_ms"]) for g in pl["gaps"]["top"]]
pe_gaps = [(g["t_ms"], g["gap_ms"]) for g in pe["gaps"]["top"]]


def gm(comp, key):
    return comp["gpu_metrics"][key]["mean"]


sec3 = f"""
<h2 id="s3">3 · L1：nsys 时间轴与 GPU 利用率</h2>
<p>L1 回答"调用之间"的问题：GPU 到底有没有闲着？窗口严格限定在组件自身的 NVTX 区间内，不含 init、graph 捕获与 warmup。</p>

<table class="data">
<thead><tr><th>项目</th><th class="n">Planner</th><th class="n">Perception</th><th>说明</th></tr></thead>
<tbody>
<tr><td>NVTX 测量窗口</td><td class="n">1 858.89 ms</td><td class="n">1 341.16 ms</td><td><code>QWEN_DRIVE_SAMPLE_TRAJECTORY[BS=1]</code> / <code>QWEN_DRIVE_PERCEPTION</code></td></tr>
<tr><td>窗口内 kernel 数</td><td class="n">{pl["kernels"]["count"]:,}</td><td class="n">{pe["kernels"]["count"]:,}</td><td>CUPTI kernel 活动</td></tr>
<tr><td>kernel 累计忙碌时间</td><td class="n">{num(pl["kernels"]["busy_ms"],2)} ms</td><td class="n">{num(pe["kernels"]["busy_ms"],2)} ms</td><td>区间并集</td></tr>
<tr><td><b>GPU busy 率</b></td><td class="n"><b>{num(pl["kernels"]["util_pct"],2)}%</b></td><td class="n"><b>{num(pe["kernels"]["util_pct"],2)}%</b></td><td>≥0.5 ms 空隙共 {num(pl["gaps"]["total_ms"],2)} / {num(pe["gaps"]["total_ms"],2)} ms</td></tr>
<tr><td>≥0.5 ms 空隙个数</td><td class="n">{pl["gaps"]["count"]}</td><td class="n">{pe["gaps"]["count"]}</td><td>阈值 0.5 ms</td></tr>
<tr><td>GPC 时钟</td><td class="n">{num(gm(pl,"GPC Clock Frequency [MHz]")/1e9,3)} GHz</td><td class="n">{num(gm(pe,"GPC Clock Frequency [MHz]")/1e9,3)} GHz</td><td>GPU Metrics 采样值（原始单位 Hz）</td></tr>
</tbody></table>

<h3>3.1 Planner：10 步去噪的节奏</h3>
<p>整个采样阶段由 <b>10 次 <code>myelinGraphExecute</code></b> 组成，每次 64.3–64.7 ms（合计 643.8 ms），相邻两次间隔恒定为 <b>≈184.6 ms</b>。也就是说每步里约 35% 是被 Myelin 包住的一段，其余 65% 是引擎里散落的 GEMM / 逐元素 kernel。</p>
{timeline(pl["window"]["dur_ms"], pl_myelin, pl_gaps)}
<p class="legend"><i style="background:#2c5282"></i>Myelin 图执行区间 <i style="background:#e53e3e"></i>≥0.5 ms 空隙 <i style="background:#edf2f7;border:1px solid #cbd5e0"></i>窗口背景（其余为其它 kernel）</p>

<h4>利用率条形图（每 10 ms 一个 bin，纵轴 = 该 bin 内 kernel 占用率）</h4>
{spark(pl["bins_util_pct"])}
<p class="legend">几乎全是 98%+，每隔约 19 个 bin 出现一次 78–84% 的凹陷——正好对应 <b>每步结束时的同步点</b>（约 19 × 10 ms = 190 ms ≈ 一个去噪步）。这进一步否定了"GPU 在等 CPU"的整体判断。</p>

<h4>≥0.5 ms 的空隙明细（共 {num(pl["gaps"]["total_ms"],3)} ms / {pl["gaps"]["count"]} 次）</h4>
<table class="data">
<thead><tr><th class="n">窗口内时刻 (ms)</th><th class="n">空隙 (ms)</th><th>前一个 kernel</th><th>后一个 kernel</th></tr></thead>
<tbody>{pl_gap_rows}</tbody></table>
<p class="legend">最大的一次 6.15 ms 出现在 <code>initializeMRopeCosSin</code>（RoPE 表首次构造）之后，属首步一次性开销；其余 10 次都在 1.0–1.9 ms，来自每一步的 host 侧准备。合计仅占窗口的 1.1%。</p>

<h3>3.2 Perception：158 ms 的主机侧前置区</h3>
{timeline(pe["window"]["dur_ms"], [(r["t_ms"], r["dur_ms"]) for r in pe["inner_ranges_list"] if r["name"] == "myelinGraphExecute"], pe_gaps)}
<p class="legend"><i style="background:#2c5282"></i>单次 <code>myelinGraphExecute</code> = 914.7 ms <i style="background:#e53e3e"></i>空隙</p>

<div class="warn"><b>关键发现：窗口开头有 158.4 ms 完全没有 kernel。</b>
这 158 ms 里 CUPTI 只记录到 21 次 memcpy（合计 1.54 ms / 186 MB），说明绝大部分时间花在 <b>CPU 侧把 15 组输入绑定搬进 mirror tensor</b>（<code>fillBinding</code> → <code>std::memcpy</code>，CUDA 看不见）。它占感知阶段的 <b>11.8%</b>，且完全不在 TRT 逐层表的统计范围内。
<a class="src" href="#src-l1">S2</a><a class="src" href="#src-s7">S7</a></div>

<table class="data">
<thead><tr><th class="n">窗口内时刻 (ms)</th><th class="n">空隙 (ms)</th><th>前一个 kernel</th><th>后一个 kernel</th></tr></thead>
<tbody>{pe_gap_rows}</tbody></table>
<p class="legend">末尾 9.86 ms 是 <code>enqueueV3</code> 之后到 NVTX 区间结束之间的收尾（输出拷贝与解码）。</p>

<h3>3.3 GPU Metrics：SM 占满，但发射率与张量利用率极低</h3>
<table class="data">
<thead><tr><th>指标（窗口内均值）</th><th class="n">Planner</th><th class="n">Perception</th><th>含义</th></tr></thead>
<tbody>
<tr><td><code>GR Active [Throughput %]</code></td><td class="n">{num(gm(pl,"GR Active [Throughput %]"),1)}</td><td class="n">{num(gm(pe,"GR Active [Throughput %]"),1)}</td><td>整个 GPU 计算阵列在忙</td></tr>
<tr><td><code>SMs Active [Throughput %]</code></td><td class="n">{num(gm(pl,"SMs Active [Throughput %]"),1)}</td><td class="n">{num(gm(pe,"SMs Active [Throughput %]"),1)}</td><td>SM 处于活跃状态的比例</td></tr>
<tr><td><b><code>SM Issue [Throughput %]</code></b></td><td class="n"><b>{num(gm(pl,"SM Issue [Throughput %]"),1)}</b></td><td class="n"><b>{num(gm(pe,"SM Issue [Throughput %]"),1)}</b></td><td>指令发射槽的占用——反映"真在算"的程度</td></tr>
<tr><td><b><code>Tensor Active [Throughput %]</code></b></td><td class="n"><b>{num(gm(pl,"Tensor Active [Throughput %]"),1)}</b></td><td class="n"><b>{num(gm(pe,"Tensor Active [Throughput %]"),1)}</b></td><td>张量核（HMMA/TF32）占用率</td></tr>
<tr><td><code>Compute Warps in Flight [Throughput %]</code></td><td class="n">{num(gm(pl,"Compute Warps in Flight [Throughput %]"),1)}</td><td class="n">{num(gm(pe,"Compute Warps in Flight [Throughput %]"),1)}</td><td>同时驻留 warp 的比例</td></tr>
<tr><td><code>Compute Warps in Flight [Avg Warps per Cycle]</code></td><td class="n">{num(gm(pl,"Compute Warps in Flight [Avg Warps per Cycle]"),1)}</td><td class="n">{num(gm(pe,"Compute Warps in Flight [Avg Warps per Cycle]"),1)}</td><td>上限 96 warp/周期</td></tr>
</tbody></table>

<div class="ok"><b>解读。</b>SMs Active 92.4% 说明 SM 几乎一直有活干，但 SM Issue 只有 22.0%、Tensor Active 只有 7.6%。这是典型的<b>"SM 被大量访存受限的逐元素 kernel 占住、计算管线空转"</b>。<br>
换算：Planner 采样阶段 1.86 s 里，张量核真正活跃的时间只有约 <b>0.14 s</b>。剩余 1.7 s 主要是数据搬运与地址计算。</div>

<div class="verdict"><b>§3 结论。</b>三层测量的第一层已经把 H3 的"launch 开销 / CPU 等待"主线排除：
Planner 的 GPU busy 率 97.45%、空隙只占 1.1%；Perception 的空隙虽然占到 12.85%，但其中 158.4 ms 是<b>主机侧的输入装载</b>（CUDA 不可见），
并非 GPU 等待调度。真正的问题在 kernel 内部——SM 被占满、指令发射率和张量利用率却只有两成——必须进入 L2/L3。</div>
"""


# ------------------------------------------------------------------ section 4
def minibar(v, maxv, width=220, height=16, color="#2b6cb0"):
    bw = max(1.5, v / maxv * width)
    return (
        f'<svg viewBox="0 0 {width} {height}" style="width:{width}px;max-width:100%;height:{height}px" '
        f'preserveAspectRatio="none"><rect x="0" y="2" width="{bw:.1f}" height="{height-4}" rx="2" fill="{color}" opacity="0.85"/></svg>'
    )


def cat_table(comp):
    o = []
    maxv = max(a["ms"] for a in L2[comp]["agg"])
    for a in L2[comp]["agg"]:
        if a["ms"] < 0.05:
            continue
        o.append(
            f'<tr><td>{esc(a["cat"])}</td><td class="n">{a["n"]}</td><td class="n">{num(a["ms"],2)}</td>'
            f'<td class="n">{num(a["pct"],2)}%</td><td>{minibar(a["ms"], maxv)}</td></tr>'
        )
    return "".join(o)


def sig_table(comp, topn=10):
    o = []
    for k, v in L2SIG[comp][:topn]:
        o.append(
            f'<tr><td class="ten" title="{esc(k)}">{esc(k[:92])}</td><td class="n">{v["n"]}</td>'
            f'<td class="n">{num(v["ms"],2)}</td><td class="n">{num(v["ms"]/v["n"],3)}</td>'
            f'<td class="n">{num(100*v["ms"]/L2[comp]["total"],2)}%</td></tr>')
    return "".join(o)


def layer_table(comp, topn=10):
    o = []
    for r in sorted(L2[comp]["rows"], key=lambda r: -r["time"])[:topn]:
        o.append(
            f'<tr><td class="ten" title="{esc(r["name"])}">{esc(r["name"][:74])}</td>'
            f'<td class="n">{num(r["time"],2)}</td><td class="n">{num(r["avg"],3)}</td>'
            f'<td class="n">{num(r["med"],3)}</td><td class="n">{num(r["pct"],2)}%</td></tr>'
        )
    return "".join(o)


sec4 = f"""
<h2 id="s4">4 · L2：TensorRT 逐层归因</h2>
<p>L1 说明了"GPU 一直忙"，L2 回答"忙在哪个层"。做法是给引擎挂仓库自带的 <code>LayerProfiler</code> 单例（<code>--enable-layer-profile</code>），
让 TensorRT 在每次 <code>enqueueV3</code> 时回调 <code>reportLayerTime()</code>，输出逐层耗时表。<a class="src" href="#src-s4">S4</a></p>

<div class="note"><b>读表口径（三个坑，必须先说明）。</b>
<ol style="margin:6px 0 0 20px">
<li><code>LayerProfiler</code> 是<b>单例</b>且只有一份 <code>mLayers</code>，所以 planner 与 perception 必须在<b>两个进程</b>里分别采集，不能同进程并挂。</li>
<li>层耗时是<b>跨迭代累加</b>的（<code>timeMs += </code>），不是单次值。本报告统一用"累计值 / 表尾 <code>Stage Total</code>"，单次值用 <code>Avg.(ms)</code> 列。Planner 迭代 <b>10</b> 次（10 步去噪），Perception 迭代 <b>1</b> 次。</li>
<li>表尾那行 <code>Stage Total</code> <b>不是一层</b>，它是所有层之和。初次解析时若把它当层一起累加，总和会正好翻倍（3 639.79 = 2 × 1 819.95）——本报告已剔除该行。</li>
</ol></div>

<table class="data">
<thead><tr><th>组件</th><th class="n">层数</th><th class="n">迭代次数</th><th class="n">层耗时求和 (ms)</th><th class="n">表尾 Stage Total (ms)</th><th class="n">偏差</th></tr></thead>
<tbody>
<tr><td>Planner</td><td class="n">{len(L2["planner"]["rows"])}</td><td class="n">10</td><td class="n">{num(L2["planner"]["total"],2)}</td><td class="n">{num(L2["planner"]["stage_total_printed"],2)}</td><td class="n">−{num(100*(1-L2["planner"]["total"]/L2["planner"]["stage_total_printed"]),3)}%</td></tr>
<tr><td>Perception</td><td class="n">{len(L2["perception"]["rows"])}</td><td class="n">1</td><td class="n">{num(L2["perception"]["total"],2)}</td><td class="n">{num(L2["perception"]["stage_total_printed"],2)}</td><td class="n">−{num(100*(1-L2["perception"]["total"]/L2["perception"]["stage_total_printed"]),3)}%</td></tr>
</tbody></table>
<p class="legend">求和与表尾一致（差 0.1 ms 来自表格的两位小数舍入），说明解析正确。层耗时求和又与 nsys kernel busy 相差 0.47% / 0.58%（§1.1），说明<b>逐层表覆盖了几乎 100% 的 GPU 时间</b>，没有大片遗漏。</p>

<h3>4.1 按算子类别聚合</h3>
<p>Myelin 把整段 pointwise 子图融合成一个 kernel，层名就是算子序列（例如 <code>__myl_AddSqrtDivMulMulCastTranSlic...</code>）。
因此类别是从<b>层名中的算子词</b>推断出来的<b>报告标签</b>，不是引擎元数据。<a class="src" href="#src-s7">S7</a></p>

<div class="grid g2">
<div class="card"><h4>Planner（层耗时合计 {num(L2["planner"]["total"],2)} ms）</h4>
<table class="data">
<thead><tr><th>类别</th><th class="n">层数</th><th class="n">累计 (ms)</th><th class="n">占比</th><th>相对量</th></tr></thead>
<tbody>{cat_table("planner")}</tbody></table></div>
<div class="card"><h4>Perception（层耗时合计 {num(L2["perception"]["total"],2)} ms）</h4>
<table class="data">
<thead><tr><th>类别</th><th class="n">层数</th><th class="n">累计 (ms)</th><th class="n">占比</th><th>相对量</th></tr></thead>
<tbody>{cat_table("perception")}</tbody></table></div>
</div>

<div class="warn"><b>Planner 的关键读数：Norm+调制（44.56%）+ 其它 pointwise（35.06%）+ 布局变换（14.12%）= 93.7%。</b>
也就是说，Planner 的采样阶段几乎<b>全部</b>花在逐元素 / 布局类 kernel 上，GEMM 只占 1.6%（这是因为它被 Myelin 融合或用 TF32 kernel 单独跑，见 §5）。
这和 §3 的 GPU Metrics 完全吻合：<code>SMs 92.4%</code> 但 <code>Tensor Active 7.6%</code>。</div>

<h3>4.2 按算子签名聚合（Top 10）</h3>
<p>把层名里的哈希（<code>_0x…</code>）与实例序号（<code>_myl0_N</code>）抹掉后归并，得到"同一段融合子图的 N 个实例"。这比单层表更能说明"一处代码改动能覆盖多少时间"。</p>

<div class="grid g2">
<div class="card"><h4>Planner</h4>
<table class="data">
<thead><tr><th>算子签名（实例化前）</th><th class="n">层数</th><th class="n">累计 (ms)</th><th class="n">单层均值</th><th class="n">占比</th></tr></thead>
<tbody>{sig_table("planner")}</tbody></table>
<p class="legend">第一名 <code>__myl_AddSqrtDivMulMulCastTranSlicSlicSlicMulMulSlicMulAddMulSubConcConcCastConcReshReplReshTran</code>
共 <b>24 个实例</b>、累计 <b>613.05 ms</b>，恰好等于 ncu 实测的 planner_bigfuse 族（240 次发射 = 24 层 × 10 步，累计 613.6 ms）。两套测量独立指向同一块时间。</p></div>
<div class="card"><h4>Perception</h4>
<table class="data">
<thead><tr><th>算子签名（实例化前）</th><th class="n">层数</th><th class="n">累计 (ms)</th><th class="n">单层均值</th><th class="n">占比</th></tr></thead>
<tbody>{sig_table("perception")}</tbody></table>
<p class="legend">第一名 <code>__myl_DivMulReshTranReshCastConcReshMoveMulSumCastResh</code> 只有 <b>6 个实例</b>，却吃掉 <b>557.25 ms（48.0%）</b>，
平均每个实例 <b>92.9 ms</b>。这是全场最集中的一笔开销。</p></div>
</div>

<h3>4.3 单层耗时 Top 10</h3>
<div class="grid g2">
<div class="card"><h4>Planner（累计值，10 次迭代）</h4>
<table class="data">
<thead><tr><th>层名</th><th class="n">累计 (ms)</th><th class="n">单次均值</th><th class="n">中位数</th><th class="n">占比</th></tr></thead>
<tbody>{layer_table("planner")}</tbody></table>
<p class="legend">前 8 名的累计值都是 25.55 ms，单次 2.556 ms —— 它们是同一条融合路径的 8 个不同实例，逐个看会低估问题，必须按 §4.2 聚合。</p></div>
<div class="card"><h4>Perception（单次迭代）</h4>
<table class="data">
<thead><tr><th>层名</th><th class="n">累计 (ms)</th><th class="n">单次均值</th><th class="n">中位数</th><th class="n">占比</th></tr></thead>
<tbody>{layer_table("perception")}</tbody></table>
<p class="legend">第 1 名 <code>n0_myl0_93</code> 与 nsys 里唯一的 <code>voxelPoolKernel</code>（97.30 ms）对上，说明这就是自研 voxel_pool 插件层。</p></div>
</div>

<h3>4.4 逐层表的三个局限（决定了为什么还要 L3）</h3>
<table class="data">
<thead><tr><th>局限</th><th>表现</th><th>谁来补</th></tr></thead>
<tbody>
<tr><td>不含 dtype</td><td>表里看不出某层是 bf16 还是 TF32/fp32；Planner 的 640 次 TF32 GEMM 在层表中<b>完全看不到 gemm 字样</b></td><td>L3（张量管线 % vs FMA %）</td></tr>
<tr><td>层名即算子序列</td><td><code>__myl_*</code> 的语义要按词推断，无法直接映射到模型模块名</td><td>L3（kernel 名 + shape）+ S7（源码）</td></tr>
<tr><td>分母是层耗时之和</td><td>看不到 kernel 之间的空隙、memcpy、CPU 侧装载</td><td>L1（已经做了，见 §3）</td></tr>
</tbody></table>

<div class="verdict"><b>§4 结论。</b>
① Planner 的层耗时 93.7% 在逐元素/布局类融合层上，其中<b>单一算子签名占 613.05 ms（33.7%）</b>，属于 adaLN + RMSNorm 的调制链；
② Perception 的层耗时 <b>48.0% 集中在 6 个实例</b>（平均每个 92.9 ms），是"注意力加权后做 Mul/Sum 归约"的巨型融合体；
③ 逐层表<b>无法给出 dtype</b>，而 Planner 的 TF32 GEMM 恰恰是最大单笔算力开销——必须进 L3。</div>
"""

# ------------------------------------------------------------------ section 5
PL3 = [
    "planner_bigfuse", "xmma_tf32", "cast", "softmax", "bf16gemm", "gatherkv"
]
PE3 = [
    "percep_divmul", "percep_reshslic", "voxelpool", "percep_grid",
    "percep_gemm", "percep_gath", "percep_reshmean"
]


def l3_table(tags, busy):
    o = []
    for t in tags:
        r = L3ROWS[t]
        tot, cnt = L3_TIME[t]
        o.append(
            f'<tr><td>{esc(L3_META[t][0])}</td><td class="ten" title="{esc(r["name"])}">{esc(r["name"][:58])}</td>'
            f'<td class="n">{cnt}</td><td class="n">{num(tot,2)}</td><td class="n">{num(100*tot/busy,2)}%</td>'
            f'<td class="n">{num(r["dur"],3)}</td><td class="n">{num(r["sm"],1)}</td><td class="n">{num(r["mem"],1)}</td>'
            f'<td class="n">{num(r["occ"],1)}</td><td class="n">{num(r["ten"],1)}</td><td class="n">{num(r["fma"],1)}</td>'
            f'<td class="n">{num(r["gbps"],0)}</td></tr>')
    return "".join(o)


def l3_cards(tags):
    o = []
    for t in tags:
        r = L3ROWS[t]
        tot, cnt = L3_TIME[t]
        o.append(
            f"""<div class="card"><h4>{esc(L3_META[t][0])} <span class="tag t-na">{t}</span></h4>
<table class="data">
<tbody>
<tr><td style="width:150px">kernel</td><td class="ten">{esc(r["name"])}</td></tr>
<tr><td>nsys 累计 / 发射次数</td><td class="n">{num(tot,2)} ms / {cnt} 次</td></tr>
<tr><td>ncu 单次时长</td><td class="n">{num(r["dur"],3)} ms</td></tr>
<tr><td>Grid / Block</td><td class="ten">{esc(r["grid"])} / {esc(r["blk"])}</td></tr>
<tr><td>SM Throughput</td><td class="n">{num(r["sm"],2)}%</td></tr>
<tr><td>Compute Memory Pipeline</td><td class="n">{num(r["mem"],2)}%</td></tr>
<tr><td>张量管线 / FMA 管线</td><td class="n">{num(r["ten"],2)}% / {num(r["fma"],2)}%</td></tr>
<tr><td>占用率（warps_active）</td><td class="n">{num(r["occ"],2)}%</td></tr>
<tr><td>每线程寄存器 / waves</td><td class="n">{esc(r["regs"])} / {num(r["waves"],1)}</td></tr>
<tr><td>L2 请求字节 / 派生带宽</td><td class="n">{num(r["l2"],1)} MB / {num(r["gbps"],0)} GB/s</td></tr>
</tbody></table></div>""")
    return "".join(o)


QUAD = quad([(L3ROWS[t]["mem"], L3ROWS[t]["sm"], 7, L3_META[t][0],
              "#c53030" if L3_META[t][1] == "perception" else "#2c5282")
             for t in PL3 + PE3])

sec5 = f"""
<h2 id="s5">5 · L3：ncu kernel 级证据</h2>
<p>L2 只能说明"谁占时间"，L3 说明"为什么慢"。用 Nsight Compute 对 L2/L1 定位出的 13 类 kernel 逐一采集硬件计数器。
每个 kernel 只取<b>一行代表数据</b>（最长的那个实例或最先命中的那个），nsys 的累计时长用于还原"这一族总共多少"，两者分工明确。<a class="src" href="#src-s5">S5</a></p>

<div class="note"><b>采集命令与口径（可复现）。</b>
<pre><code>ncu --target-processes all --kernel-name regex:".*&lt;子串&gt;.*" --launch-skip N --launch-count M \\
    --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\\
gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,\\
sm__warps_active.avg.pct_of_peak_sustained_active,\\
sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,\\
smsp__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed,\\
smsp__inst_executed_pipe_tensor.sum,lts__t_bytes.sum,gpu__time_duration.sum,\\
launch__registers_per_thread,launch__waves_per_multiprocessor \\
    --csv --page raw --log-file out.csv ./llm_inference ...</code></pre>
① 所有百分比都是 ncu 对<b>该设备峰值</b>归一化后的值，因此不需要引入任何"理论算力/带宽"假设；
② Thor (GB10B) 上 <code>dram__*</code> 计数器不存在，"带宽"一列是 <code>lts__t_bytes.sum / gpu__time_duration</code>，即<b>L2 请求字节吞吐</b>，是 HBM 流量的下界；
③ ncu 会 replay kernel 并锁频，单次时长与真实运行可能相差 ±几 %（§1.1 实测 −1.0%）。</div>

<h3>5.1 全部采集点的硬件指标总表</h3>
<table class="data">
<thead><tr><th>语义（推断）</th><th>kernel 名</th><th class="n">发射</th><th class="n">nsys 累计<br>(ms)</th><th class="n">占 busy</th>
<th class="n">ncu 时长<br>(ms)</th><th class="n">SM<br>%</th><th class="n">Mem<br>%</th><th class="n">Occ<br>%</th><th class="n">Tensor<br>%</th><th class="n">FMA<br>%</th><th class="n">L2 带宽<br>(GB/s)</th></tr></thead>
<tbody>
<tr style="background:#eaf0f7"><td colspan="12"><b>Planner（窗口 busy 1 811.42 ms）</b></td></tr>
{l3_table(PL3, 1811.42)}
<tr style="background:#eaf0f7"><td colspan="12"><b>Perception（窗口 busy 1 168.80 ms）</b></td></tr>
{l3_table(PE3, 1168.80)}
</tbody></table>
<p class="legend">"占 busy"= nsys 该族累计时长 / 窗口内 kernel 忙碌总时间，可直接加总对照。<code>percep_gemm</code> 的 67 次 = 34 + 19 + 14，对应 nsys 里三个不同 tile 形状的 Conv3D implicit_gemm。</p>

<h3>5.2 象限落点：谁被算力卡住，谁被访存卡住</h3>
{QUAD}
<p class="legend"><i style="background:#2c5282"></i>Planner kernel <i style="background:#c53030"></i>Perception kernel。横轴 = Compute Memory Pipeline 吞吐，纵轴 = SM Throughput，均为占设备峰值百分比；虚线是 x = y。</p>

<table class="data">
<thead><tr><th>象限</th><th>判据</th><th>落在里面的 kernel</th><th>含义与对策</th></tr></thead>
<tbody>
<tr><td><b>计算受限</b></td><td>SM% 高且 Mem% 也高，但 SM 更靠上</td><td><code>percep_gemm</code>（SM 80.5 / Mem 89.1 / Tensor <b>75.1</b>）</td><td>唯一"跑得好"的算子：张量核打满。再压只能减 FLOPs 或换精度</td></tr>
<tr><td><b>访存受限</b></td><td>Mem% 明显高于 SM%</td><td><code>percep_grid</code>（<b>99.1</b> / 16.2）、<code>planner_bigfuse</code>（69.3 / 19.6）、<code>xmma_tf32</code>（58.6–79.6 / 26.3–38.9）、<code>percep_divmul</code>（47.3 / 38.0）、<code>cast</code>（36.6 / 19.1）</td><td>时间花在搬数据。对策是<b>减少字节数</b>（降精度、去 fp32、消除中间张量落地），而不是换更好的指令</td></tr>
<tr><td><b>延迟受限</b></td><td>SM% 与 Mem% 都不高</td><td><code>voxelpool</code>（18.2 / 26.7）、<code>percep_reshslic</code>（42.2 / 18.0）、<code>bf16gemm</code>（14.6 / 38.1）、<code>percep_gath</code>（32.8 / 21.7）、<code>percep_reshmean</code>（40.3 / 26.5）</td><td>受 grid 太小、占用率低或访存不连续限制。<code>voxelpool</code> 占用率 99.7% 却只有 18% SM——是"人很多但没活干"（长尾/分支发散）</td></tr>
<tr><td><b>整数/地址管线</b></td><td>SM% 高、Tensor 与 FMA 都低</td><td><code>gatherkv</code>（SM 75.7 / FMA 17.5 / Tensor 0）、<code>softmax</code>（26.3 / 12.7 / 0）</td><td>时间在算地址与比较。gatherPagedKV 的 SM 75.7% 是"假忙"</td></tr>
</tbody></table>

<h3>5.3 Planner 侧逐个 kernel 的证据</h3>
<div class="grid g2">{l3_cards(PL3)}</div>

<h4>Planner 的三条硬证据</h4>
<ol>
<li><b>TF32 GEMM 确实跑在 fp32 家族上，而且严重欠占用。</b><code>sm80_xmma_gemm_f32f32_tf32f32</code> 的张量管线 21.8–23.7%，FMA 管线 4.2–6.3%，占用率仅 <b>15.2–16.5%</b>，
代表实例的 grid 只有 <code>(1,2,16)</code>（32 个 CTA）、waves 1.14——整卡基本没被铺满。640 次发射累计 <b>565.35 ms</b>，
占窗口 kernel 忙碌时间 31.2%（占采样阶段墙钟 30.8%）。<a class="src" href="#src-s5">S5</a></li>
<li><b>adaLN/Norm 融合体是纯搬运。</b><code>planner_bigfuse</code> 张量管线 0%、FMA 仅 3.0%，但 <code>Compute Memory Pipeline 69.3%</code>、派生带宽 <b>443 GB/s</b>（全场最高）、
单次 2.542 ms、grid 131 872 个 CTA、waves 1 570。它的层名（Add→Sqrt→Div→Mul→Cast→Trans→Slic→…→Conc→Resh→Repl）说明中间结果反复落地又拼回，
<b>融合只省了 launch，没省显存带宽</b>。<a class="src" href="#src-s5">S5</a><a class="src" href="#src-s4">S4</a></li>
<li><b>Attention 确实被拆成原语，但不是主因。</b>310 次独立 softmax（每步 31 次），单次 0.206 ms、grid 800 个 CTA、占用率 80.6%——kernel 本身健康，只是数量多。
层表中对应的 <code>__myl_MulAddMaxrSubExpSumDivMul</code> 31 个实例合计 66.43 ms，仅占 <b>3.65%</b>。H1 的"首要热点"不成立。<a class="src" href="#src-s4">S4</a><a class="src" href="#src-s5">S5</a></li>
</ol>

<h3>5.4 Perception 侧逐个 kernel 的证据</h3>
<div class="grid g2">{l3_cards(PE3)}</div>

<h4>Perception 的三条硬证据</h4>
<ol>
<li><b>48% 的时间在一个 kernel 里，而它几乎只做乘加和。</b><code>percep_divmul</code> 单次 <b>91.35 ms</b>、grid 5 242 880 个 CTA、waves 31 208、L2 请求 <b>23 630 MB</b>（派生 259 GB/s）、
张量管线 0%、FMA 12.8%。6 个实例累计 553.96 ms。这是"多相机 BEV 特征加权 + 沿相机维求和"的融合体，纯访存。<a class="src" href="#src-s5">S5</a></li>
<li><b>3D 卷积不是瓶颈，反而是全场模范。</b><code>percep_gemm</code>（cutlass Conv3D implicit_gemm bf16）：SM 80.5%、Compute Memory 89.1%、<b>张量管线 75.1%</b>，
67 次累计 103.28 ms，占 8.8%。H5（Conv3D 主导）被否定：它占比不到 10%，且效率是所有算子里最高的。<a class="src" href="#src-s5">S5</a></li>
<li><b>GridSample 是唯一被 LSU 打满的 kernel。</b><code>percep_grid</code> 的 <code>Compute Memory Pipeline 99.07%</code>、占用率 90.8%、张量 0%、派生带宽 388 GB/s。
可变形采样（900 query × 8 cam × 4 level）确实访存密集，但 6 次累计 56.63 ms，只占 4.8%——优化它收益有限。<a class="src" href="#src-s5">S5</a></li>
</ol>

<div class="note"><b>voxelPool 为什么"占用率 99.7% 但 SM 只有 18.2%"？</b>
占用率（<code>sm__warps_active</code>）只说明 warp 槽位被占着，不说明 warp 在发指令。voxelPool 每个输出体素要做动态范围扫描与分支判断，
warp 大量时间停在等待与发散上，因此出现"高占用率 + 低吞吐"的典型形态。它的 97.30 ms 是"结构性低效"，不是数据量问题，单靠降精度收效很小，
需要改算法（例如把动态范围改为预计算的静态索引）。<a class="src" href="#src-s5">S5</a></div>

<div class="verdict"><b>§5 结论。</b>Planner 与 Perception 的低效是<b>两种不同病</b>：
Planner 是"fp32/TF32 家族 + 高带宽逐元素层 + 小 grid"，属<b>数据类型与融合质量问题</b>；
Perception 是"巨型逐元素融合体 + 一个算法性低效的自研 kernel"，属<b>中间张量落地产生的带宽问题</b>。
两者共同点是——<b>张量核几乎全程闲置（7.6% / 6.3%）</b>，而卡上的访存与地址管线被顶满。</div>
"""

# ------------------------------------------------------------------ section 6
H_ROWS = [
    ("H1", "planner 的注意力因分解成 MatMul+Softmax 原语，是首要热点",
     '<span class="tag t-part">部分成立</span>',
     "确实被拆成原语：每步 31 个独立 softmax（共 310 次），softmax 层类 69.10 ms。但只占层耗时 3.80%，<b>不是首要热点</b>；且 softmax kernel 本身占用率 80.6%、Mem 44%，不算低效。",
     "S2 / S4 / S5"),
    ("H2", "planner 的 fp32 强制路径占主要时间",
     '<span class="tag t-yes">成立（占 31.2%）</span>',
     "640 次 <code>sm80_xmma_gemm_f32f32_tf32f32</code> 累计 565.35 ms，是单笔最大开销；ncu 证实张量管线仅 21.8–23.7%、FMA 4.2–6.3%，即 fp32 家族运算；占用率仅 15–16%。",
     "S2 / S5"),
    ("H3", "小 shape GEMM 占用率极低 + launch 开销显著",
     '<span class="tag t-part">前半成立，后半否定</span>',
     "占用率确实低（TF32 GEMM 15.2–16.5%，waves 1.14，grid 32 个 CTA）。但<b>launch 开销不是问题</b>：GPU busy 97.45%，≥0.5 ms 空隙仅 21.08 ms（1.1%）。",
     "S2 / S3 / S5"),
    ("H4", "10 步去噪存在可压缩空间", '<span class="tag t-na">本次未判定</span>',
     "10 步近似线性（每步间隔 184.6 ms，10 次 myelinGraphExecute 各 64.3–64.7 ms），结构性前提成立；但<b>步数-精度权衡需 A/B 轨迹对比</b>，本次未采集，不做结论。",
     "S2"),
    ("H5", "perception 的 3D 卷积占主导", '<span class="tag t-no">否定</span>',
     "Conv3D implicit_gemm 仅占 9.9%（115.82 ms / 1168.80 ms），且是全场效率最高的算子（张量管线 75.1%）。真正的头部是 6 个巨型融合 kernel（48.0%）。",
     "S2 / S4 / S5"),
    ("H6", "deformable attention（grid_sample + fp32）是第二热点",
     '<span class="tag t-part">部分成立</span>',
     "<code>percep_grid</code> 的 Compute Memory Pipeline <b>99.07%</b>，访存主导确认；GridSample 层类 72.78 ms（6.26%）。但排不到第二：布局变换 206.01 ms、其它 pointwise 227.99 ms 都比它大。",
     "S4 / S5"),
    ("H7", "1.69 M 点索引输入 + voxel_pool 不可忽略",
     '<span class="tag t-part">部分成立（合计约 20%）</span>',
     "voxel_pool 97.30 ms（8.3%，占用率 99.7% 但 SM 18.2%）；输入装载 <b>158.44 ms（11.8%）</b>。但注意：窗口内 GPU 可见的 memcpy 只有 21 次 / 1.54 ms / 186 MB，<b>瓶颈在 CPU 侧 fillBinding，不是 H2D 传输</b>。",
     "S2 / S5"),
    ("H8", "跨设备 plan 造成 9–17% 系统性劣化", '<span class="tag t-na">沿用上一轮结论</span>',
     "本轮未在车端重建引擎，无法新增证据。上一轮实测偏差 9–17%，仍建议作为 P0 前置项（车端原地重建后再复测）。", "外部结论"),
]
sec6 = f"""
<h2 id="s6">6 · 假设 H1–H8 判定</h2>
<p>假设定义见 <a href="file:///home/apal/ssd2t/zhaotao/code/driveos-llm/docs/qwen-drive-analysis/performance/01-planner-perception-latency-analysis-plan.md">01 文档</a>。判定只用本报告的可溯源数据，<b>"部分成立"会明确区分成立的是哪一半</b>。</p>
<table class="data">
<thead><tr><th>编号</th><th>假设</th><th>判定</th><th>证据与说明</th><th>来源</th></tr></thead>
<tbody>
{''.join(f'<tr><td><b>{h}</b></td><td>{esc(t)}</td><td>{v}</td><td>{e}</td><td class="ten">{s}</td></tr>' for h, t, v, e, s in H_ROWS)}
</tbody></table>

<div class="grid g4" style="margin-top:18px">
<div class="kpi" style="border-left-color:#2f855a"><div class="n">2</div><div class="t">成立</div><div class="s">H2 · H8（沿用）</div></div>
<div class="kpi" style="border-left-color:#b7791f"><div class="n">4</div><div class="t">部分成立</div><div class="s">H1 · H3 · H6 · H7</div></div>
<div class="kpi" style="border-left-color:#c53030"><div class="n">1</div><div class="t">否定</div><div class="s">H5</div></div>
<div class="kpi"><div class="n">1</div><div class="t">未判定</div><div class="s">H4（缺 A/B 轨迹）</div></div>
</div>

<div class="warn"><b>最重要的一个反转。</b>两份前置文档都把矛头指向"attention 被拆成原语"与"3D 卷积低效"，实测把这两个都推翻了：
attention 原语只占 3.8%，Conv3D 反而是最高效的算子。真正的大头是<b>两个没人注意到的融合体</b>——Planner 的 adaLN/Norm 链（613.05 ms）
与 Perception 的注意力加权归约（557.25 ms）。这也解释了为什么"逐层表里全是没听说过的层名"。</div>
"""

# ------------------------------------------------------------------ section 7
REC = [
    ("P0", "Planner：把 TF32 GEMM 换成 bf16", "31.2%（565.35 ms）",
     "640 次 <code>sm80_xmma_gemm_f32f32_tf32f32</code>；张量管线仅 21.8–23.7%、占用率 15–16%、waves 1.14。换 bf16 后同类 GEMM 的张量管线有 3–5 倍余量。",
     "中", "需回归轨迹精度（历史上 bf16 溢出曾导致 NaN，必须用 bf16 而非 fp16 导出）"),
    ("P0", "Planner：消除 adaLN/Norm 链的中间张量落地", "33.7%（613.05 ms）",
     "单签名 24 个实例；<code>Compute Memory Pipeline 69.3%</code>、派生带宽 443 GB/s、张量管线 0%。层名显示 Add→Sqrt→Div→Mul→Cast→Trans→Slic→…→Conc→Resh→Repl 反复落地。合并 Cast/Trans/Conc，或把调制写成单一 kernel。",
     "中高", "需要改 Python 导出侧的图结构，或加自定义融合 kernel 插件"),
    ("P1", "Perception：拆掉 6 个巨型 Mul/Sum 归约融合体", "48.0%（557.25 ms）",
     "单次 91.35 ms、grid 5.24 M、L2 请求 23.6 GB、张量管线 0%。沿相机维求和的中间结果应留在片上/寄存器，避免先落地再归约。",
     "中高", "需确认多相机求和是否可按 tile 分块融合"),
    ("P1", "Perception：消除 158 ms 主机侧输入装载", "11.8%（158.44 ms）",
     "窗口起始 158.436 ms 无 kernel；期间 CUPTI 仅 21 次 memcpy / 1.54 ms / 186 MB → 时间在 CPU 侧 <code>fillBinding</code> 的 <code>std::memcpy</code>。改为直接写 device/pinned buffer，或索引预计算复用。",
     "低", "最容易被低估的一项：它完全不出现在逐层表里"),
    ("P2", "Perception：voxelPool 改静态索引", "8.3%（97.30 ms）",
     "占用率 99.7% 但 SM 仅 18.2%、FMA 3.0%、派生带宽 105 GB/s → 长尾/分支发散型低效。动态范围扫描改为预计算静态索引可显著改善。",
     "中", "需保持体素化结果逐值一致"),
    ("P2", "Perception：GridSample 降精度/减 level", "4.8%（56.63 ms）",
     "<code>Compute Memory Pipeline 99.07%</code>，是唯一被 LSU 打满的 kernel。但绝对量不大，ROI 有限。",
     "中", "采样语义需逐值对齐；优先级低于 P0/P1"),
    ("P3", "Planner：融合 attention 原语", "3.8%（69.10 ms）",
     "310 次 softmax + 大量 MatMul 原语。TRT 10.14 的原生 Attention importer 有单例断言限制，且本环境为 10.13，走插件路线成本高、收益小。",
     "高", "不建议现在做；先做 P0 再看剩余占比"),
    ("P3", "Planner：CUDA graph 捕获 10 步循环", "≤1.1%（21.08 ms 上界）",
     "GPU busy 97.45%，空隙已只有 21.08 ms，因此 launch 侧可回收的空间<b>硬上界就是 1.1%</b>。与前置文档的预期相反。",
     "低", "仅作为「顺手做」的收尾项，不应作为主线"),
]
sec7 = f"""
<h2 id="s7">7 · 优化建议与优先级</h2>
<p>排序依据是<b>实测占比 × 改动风险</b>，占比全部来自本报告数据。注意 P3 里的 CUDA graph 一项：实测上界只有 1.1%，与前置文档的预期相反，已主动降级。</p>
<table class="data">
<thead><tr><th>优先级</th><th>优化项</th><th class="n">可覆盖耗时</th><th>依据（实测）</th><th class="n">风险</th><th>前置条件 / 注意</th></tr></thead>
<tbody>
{''.join(f'<tr><td><span class="tag {"t-yes" if p=="P0" else ("t-part" if p=="P1" else ("t-na" if p=="P2" else "t-no"))}">{p}</span></td><td><b>{esc(n)}</b></td><td class="n">{g}</td><td>{e}</td><td class="n">{r}</td><td>{c}</td></tr>' for p, n, g, e, r, c in REC)}
</tbody></table>

<h3>7.1 预期收益的加总口径（保守）</h3>
<table class="data">
<thead><tr><th>阶段</th><th>基线</th><th>可覆盖项</th><th class="n">可覆盖合计</th><th class="n">理论下限</th><th>说明</th></tr></thead>
<tbody>
<tr><td>Planner 采样</td><td class="n">1 836.85 ms</td><td>P0-1 (565.35) + P0-2 (613.05) + P3-1 (69.10)</td><td class="n">64.7%</td><td class="n">≈ 650 ms</td><td>按"覆盖部分全部消除"计，实际不可能全消；这是<b>上界</b></td></tr>
<tr><td>Perception 引擎</td><td class="n">1 293.37 ms</td><td>P1-1 (557.25) + P1-2 (158.44) + P2-1 (97.30) + P2-2 (56.63)</td><td class="n">67.2%</td><td class="n">≈ 425 ms</td><td>同上</td></tr>
</tbody></table>
<div class="warn"><b>不要把这些数字当承诺。</b>"可覆盖"只表示这些时间确实花在该处；改造后能收回多少取决于实现质量。
更稳妥的用法是：<b>先做 P0 两项，用同一套三层工具复测</b>，再决定 P1 的投入。</div>

<h3>7.2 建议的验证闭环</h3>
<ol>
<li>每次改动后先跑 §2 的 <code>--dumpProfile</code>（warmup 3）拿绝对耗时，与本文基线逐 stage 对比；</li>
<li>若某 stage 变慢但总时间没变，用 L1 看是否只是把时间挪到了空隙或 CPU 侧；</li>
<li>用 L2 确认目标层族的耗时真的下降了（而不是被 Myelin 重新命名后"消失"）；</li>
<li>用 L3 确认瓶颈确实转移（例如 TF32 GEMM 变 bf16 后，张量管线应从 22% 升到 50%+）；</li>
<li>Planner 必须做轨迹 A/B（末端偏差 &lt; 1 m），Perception 必须做 occ IoU 回归。</li>
</ol>
"""

# ------------------------------------------------------------------ section 8
sec8 = """
<h2 id="s8">8 · 附录</h2>

<h3>8.1 复现命令</h3>
<p>全部封装在仓库 <code>scripts/qwen-drive-profiling/</code>，用法见该目录的 <code>README.md</code>。流程固定为
<b>L2 基线 → L1 时间轴 → L3 计数器 → 汇总出报告</b>；每步只依赖上一步的产物目录。</p>
<pre><code># ---- 0 环境（板端 thor703）
export QD_TEST_DIR=/opt/map/zhaotao/qwen_drive_test      # 部署包根目录
export QD_PROF_DIR=/opt/map/zhaotao/prof/20261110        # 产物目录
export QD_TRT_LIB_DIRS=/opt/update/trt10.13_new/usr/lib/aarch64-linux-gnu:/usr/local/cuda-12.8/lib64
export QD_NCU=/opt/nvidia/nsight-compute/2025.1.1/ncu
S=scripts/qwen-drive-profiling

# ---- S1 / S4 基线 + 逐层：cudaEvent 阶段计时与 TensorRT IProfiler 逐层表
bash $S/run_l2_planner.sh
bash $S/run_l2_perception.sh

# ---- S2 / S3 L1：nsys 全量 trace，脚本尾部顺带导出 sqlite
bash $S/run_l1_planner_full.sh
bash $S/run_l1_perception_full.sh
python3 $S/analyze_nsys.py $QD_PROF_DIR/l1_planner.sqlite \\
    --range 'QWEN_DRIVE_SAMPLE_TRAJECTORY[BS=1]' -o $QD_PROF_DIR/l1_planner_analysis.json
python3 $S/analyze_nsys.py $QD_PROF_DIR/l1_perception.sqlite \\
    --range QWEN_DRIVE_PERCEPTION -o $QD_PROF_DIR/l1_perception_analysis.json

# ---- S5 L3：14 组单 kernel 硬件计数器
bash $S/run_l3_batch.sh
bash $S/run_l3_batch2.sh

# ---- 汇总：分类表 + 计数器表 + 本报告
python3 $S/parse_l2.py --planner $QD_PROF_DIR/l2_planner_profile.json.layer.txt \\
    --perception $QD_PROF_DIR/l2_perception_profile.json.layer.txt -o $QD_PROF_DIR/l2_categorized.json
python3 $S/parse_l3.py $QD_PROF_DIR/l3_planner $QD_PROF_DIR/l3_perception -o $QD_PROF_DIR/l3_parsed.json
python3 $S/gen_report.py --data-dir $QD_PROF_DIR -o $QD_PROF_DIR/report.html</code></pre>
<p class="legend">逐层表不是从日志里刮出来的：<code>--enableLayerProfile</code> 会把
<code>outputLayerProfiles()</code> 的结果直接写成 <code>&lt;profileOutputFile&gt;.layer.txt</code>。</p>

<h3>8.2 nsys sqlite 后处理查询（本报告的 kernel 族拆分即由此得出）</h3>
<pre><code>-- 窗口边界取自 NVTX
SELECT s.start, s.end FROM NVTX_EVENTS s
 WHERE s.text = 'QWEN_DRIVE_SAMPLE_TRAJECTORY[BS=1]';   -- perception 用 'QWEN_DRIVE_PERCEPTION'

-- kernel 族拆分（注意 demangledName 是 StringIds 外键，必须 join）
SELECT substr(n.value,1,26) AS fam, COUNT(*) n, ROUND(SUM(k.end-k.start)/1e6,3) ms
  FROM CUPTI_ACTIVITY_KIND_KERNEL k
  JOIN StringIds n ON n.id = k.demangledName
 WHERE k.start &gt;= :t0 AND k.end &lt;= :t1
 GROUP BY fam ORDER BY ms DESC;

-- 空隙：窗口内按 start 排序后求相邻差（阈值 0.5 ms）
SELECT k2.start - k1.end AS gap_ns, n1.value AS prev_kernel, n2.value AS next_kernel
  FROM CUPTI_ACTIVITY_KIND_KERNEL k1
  JOIN CUPTI_ACTIVITY_KIND_KERNEL k2 ON k2.start = (SELECT MIN(start) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start &gt;= k1.end)
  JOIN StringIds n1 ON n1.id = k1.demangledName JOIN StringIds n2 ON n2.id = k2.demangledName
 WHERE k1.start &gt;= :t0 AND k2.end &lt;= :t1 AND gap_ns &gt; 500000 ORDER BY gap_ns DESC;

-- 拷贝：注意列名是 bytes / copyKind / srcKind / dstKind，没有 kind 列
SELECT copyKind, COUNT(*) n FROM CUPTI_ACTIVITY_KIND_MEMCPY
 WHERE start &gt;= :t0 AND end &lt;= :t1 GROUP BY copyKind;</code></pre>

<h3>8.3 代码接入点</h3>
<p>仓库 <code>LayerProfiler</code> 本来就是完整的，本次只需把它接到两个引擎上、加一个命令行开关，并给感知加一个 NVTX 区间。</p>
<table class="data">
<thead><tr><th>文件</th><th>改动</th><th>作用</th></tr></thead>
<tbody>
<tr><td><code>cpp/action/qwenDriveActionRunner.cpp</code></td>
<td>构造里 context 建好后 <code>mContext-&gt;setProfiler(&amp;layerProfiler::LayerProfiler::getInstance());</code></td><td>让 action 引擎回报逐层耗时</td></tr>
<tr><td><code>cpp/multimodal/perception/qwenDrivePerceptionRunner.cpp</code></td>
<td>同上</td><td>让 perception 引擎回报逐层耗时</td></tr>
<tr><td><code>cpp/multimodal/perception/qwenDrivePerceptionRunner.cpp</code></td>
<td>推理入口 <code>NVTX_SCOPED_RANGE(nvtx_perception, "QWEN_DRIVE_PERCEPTION", nvtx_colors::BLUE);</code></td><td>给 nsys 一个可切窗口的区间（planner 侧原本已有 <code>QWEN_DRIVE_SAMPLE_TRAJECTORY</code>）</td></tr>
<tr><td><code>examples/multimodal/action_inference.cpp</code></td>
<td><code>bool enableLayerProfile{false};</code> + usage + <code>--enableLayerProfile</code> 长选项</td><td>命令行开关</td></tr>
<tr><td><code>examples/multimodal/action_inference.cpp</code></td>
<td>warmup 与 <code>setProfilingEnabled(true)</code> 之后 <code>layerProfiler::enableLayerProfilers();</code></td><td>必须<b>在 warmup 之后</b>开，否则表里混入 warmup 迭代</td></tr>
<tr><td><code>examples/multimodal/action_inference.cpp</code></td>
<td><code>outputLayerProfiles()</code> 写盘之后再 <code>disableLayerProfilers();</code></td><td>顺序不能反：<code>getMetrics().enabled</code> 取自 <code>mEnabled</code>，先 disable 会导致表格不落盘</td></tr>
</tbody></table>
<div class="warn">引擎是无条件挂 profiler 的（<code>reportLayerTime</code> 在未启用时立刻返回）。
逐层采集会拖慢推理，因此 <b>L2/L3 的耗时数字不能与 L1 绝对耗时混用</b>；
§2 的基线必须用不带 <code>--enableLayerProfile</code> 的 run 另行采集。</div>

<h3>8.4 原始产物清单</h3>
<table class="data">
<thead><tr><th>文件</th><th>内容</th><th>对应</th></tr></thead>
<tbody>
<tr><td><code>l2_{planner,perception}_profile.json</code></td><td>cudaEvent 阶段计时 + 显存峰值</td><td>S1 / §2</td></tr>
<tr><td><code>l2_*_profile.json.layer.txt</code></td><td>逐层耗时表（含表尾 Stage Total）</td><td>S4 / §4</td></tr>
<tr><td><code>l2_categorized.json</code></td><td>逐层表按算子类别聚合</td><td>S4 / §4.2</td></tr>
<tr><td><code>l1_*.nsys-rep</code> / <code>l1_*.sqlite</code></td><td>全量 trace 与可查询数据库</td><td>S2 / §3</td></tr>
<tr><td><code>l1_planner_analysis.json</code> / <code>l1_perception_analysis.json</code></td><td>窗口切分、kernel 列表、空隙、bin 利用率、GPU Metrics</td><td>S2·S3 / §3</td></tr>
<tr><td><code>l3_planner|perception/ncu_*.csv</code>（14 个）</td><td>逐 kernel 硬件计数器</td><td>S5 / §5</td></tr>
<tr><td><code>l3_parsed.json</code></td><td>14 个 CSV 合并后的结构化数据</td><td>S5 / §5</td></tr>
<tr><td><code>l2_*.run.log</code></td><td>引擎与 shape 日志</td><td>S6 / §2</td></tr>
</tbody></table>

<h3>8.5 度量定义速查</h3>
<table class="data">
<thead><tr><th>名词</th><th>精确定义</th><th>为什么这样定义</th></tr></thead>
<tbody>
<tr><td>GPU busy 率</td><td>窗口内所有 kernel 区间的<b>并集</b>时长 / 窗口时长（非求和，避免重叠重复计数）</td><td>多 stream 并发时求和会超过 100%</td></tr>
<tr><td>空隙</td><td>按 start 排序后，相邻 kernel 的 <code>start[i+1] − end[i]</code>，阈值 0.5 ms</td><td>低于 0.5 ms 的缝隙多为 kernel 切换噪声</td></tr>
<tr><td>层耗时</td><td><code>LayerProfiler::mLayerTime</code> 跨迭代<b>累加</b>值；单次值见 <code>Avg.(ms)</code></td><td>TRT 的 <code>reportLayerTime</code> 语义即累加</td></tr>
<tr><td>SM Throughput</td><td><code>sm__throughput.avg.pct_of_peak_sustained_elapsed</code>：SM 主要管线的最大利用率（占峰值）</td><td>Roofline 的纵轴标准代理</td></tr>
<tr><td>Compute Memory Pipeline</td><td><code>gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed</code></td><td>Thor 无 <code>dram__*</code>，用它做 Roofline 横轴</td></tr>
<tr><td>占用率</td><td><code>sm__warps_active.avg.pct_of_peak_sustained_active</code>：活跃 warp 占峰值</td><td>只反映"有人占坑"，不等于"在发指令"</td></tr>
<tr><td>L2 带宽（派生）</td><td><code>lts__t_bytes.sum / gpu__time_duration.sum</code></td><td>HBM 流量下界；非 HBM 实测带宽</td></tr>
</tbody></table>

<div class="note"><b>未做 / 不适用。</b>① 车端原地重建引擎（H8）未在本轮执行；② H4 的步数-精度 A/B 未执行；
③ ncu 的 <code>SpeedOfLight_RooflineChart</code> 依赖 DRAM 计数器，在 Thor 上不可用，故采用上述两轴百分比替代。</div>

<footer>Qwen-Drive 板端推理延迟剖析 · thor703 / DRIVE AGX Thor (GB10B) · 2026-11-10<br>
所有数字均可由 §8.1 的命令与 §8.4 的原始产物复现</footer>
"""

HTML = (
    "<!DOCTYPE html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
    "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
    "<title>Qwen-Drive 板端推理延迟剖析报告</title><style>" + CSS +
    "</style></head><body>" + HEADER + '<div class="wrap">' + TOC + sec0 +
    sec1 + sec2 + sec3 + sec4 + sec5 + sec6 + sec7 + sec8 +
    "</div></body></html>")

os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
open(OUT, "w", encoding="utf-8").write(HTML)
print("wrote", OUT, len(HTML), "bytes")
