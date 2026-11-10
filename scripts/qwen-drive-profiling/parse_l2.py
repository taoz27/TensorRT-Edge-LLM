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
"""Turn the TensorRT per-layer tables into the L2 categories used by the report.

Input is the `<profileOutputFile>.layer.txt` table written by
`action_inference --enableLayerProfile`, one file per component.
"""
import argparse
import json
import re
import sys


def parse_l2(path):
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\S.*)$",
                     line)
        if m and m.group(5).strip() != "Stage Total":
            rows.append(
                dict(time=float(m.group(1)),
                     avg=float(m.group(2)),
                     med=float(m.group(3)),
                     pct=float(m.group(4)),
                     name=m.group(5).strip()))
    return rows


# Myelin fuses every pointwise op of a subgraph into one kernel, so a layer name is an op sequence.
# Categories below are read off that sequence; they are labels for the report, not engine metadata.
def categorize(name):
    n = name.lower()
    if "implicit_gemm" in n:
        return "Conv(implicit_gemm)"
    if re.match(r"__myl_fc", n) or "_gemm_mha" in n:
        return "GEMM(Myelin Fc / MHA)"
    if "gemm" in n or "tensorop" in n or "xmma" in n:
        if "tf32" in n or "f32f32" in n:
            return "GEMM · TF32/fp32"
        return "GEMM · bf16"
    if "grid" in n:
        return "GridSample(可变形采样)"
    if "exp" in n and "sum" in n:
        return "Softmax(含掩码)"
    if "sum" in n and "divmul" in n:
        return "Mul/Sum 归约(疑似注意力加权)"
    if "mean" in n:
        return "Mean/LayerNorm 归约"
    if "sqrt" in n and "divmul" in n:
        return "Norm+调制(adaLN/RMSNorm)"
    if "silu" in n or "sigm" in n or "relu" in n or "si_lu" in n:
        return "激活(SiLU/Sigmoid/ReLU)"
    if "gath" in n or "scat" in n:
        return "Gather/Scatter"
    if any(t in n for t in ("tran", "slic", "resh", "conc", "repl", "move")):
        return "布局变换(transpose/slice/reshape/concat)"
    return "其它 pointwise"


def stage_total(path):
    m = re.search(r"([\d.]+)\s+[\d.]+\s+[\d.]+\s+100\.0\s+Stage Total",
                  open(path, encoding="utf-8", errors="replace").read())
    return float(m.group(1)) if m else None


def summarize(path):
    rows = parse_l2(path)
    total = sum(r["time"] for r in rows)
    agg = {}
    for r in rows:
        c = categorize(r["name"])
        a = agg.setdefault(c, dict(ms=0.0, n=0))
        a["ms"] += r["time"]
        a["n"] += 1
    for c, a in agg.items():
        a["pct"] = 100.0 * a["ms"] / total if total else 0.0
    return dict(rows=rows,
                total=total,
                agg=sorted([dict(cat=c, **a) for c, a in agg.items()],
                           key=lambda x: -x["ms"]),
                stage_total_printed=stage_total(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--planner",
        required=True,
        help="planner layer table (l2_planner_profile.json.layer.txt)")
    parser.add_argument(
        "--perception",
        required=True,
        help="perception layer table (l2_perception_profile.json.layer.txt)")
    parser.add_argument("-o", "--output", required=True, help="output JSON")
    args = parser.parse_args()

    out = {
        "planner": summarize(args.planner),
        "perception": summarize(args.perception)
    }
    json.dump(out, open(args.output, "w"), indent=1)
    for tag, v in out.items():
        print("=" * 30, tag, "sum_rows", round(v["total"], 2), "printed",
              v["stage_total_printed"], "n", len(v["rows"]))
        for a in v["agg"]:
            print(
                f"  {a['cat']:46s} {a['ms']:9.2f} ms {a['pct']:6.2f}%  n={a['n']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
