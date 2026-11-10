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
"""Summarise GPU activity inside one NVTX window of an nsys sqlite export.

Produces the L1 evidence of the profiling funnel: kernel busy time (sum of the
clipped kernel intervals), inter-kernel gaps, a fixed-width busy timeline and the
GPU metric counters nsys sampled while the window was open.

The sqlite file comes from `nsys export --type sqlite`, see export_sqlite step in
run_l1_*_full.sh.
"""
import argparse
import json
import sqlite3
import statistics
import sys


def analyze(db_path, range_like, out_json, bin_ms=10.0, gap_ms=0.5):
    db = sqlite3.connect(db_path)
    c = db.cursor()
    c.execute(
        "select start,end,text from NVTX_EVENTS where end is not null and text like ?",
        (range_like, ))
    ranges = c.fetchall()
    if not ranges:
        raise SystemExit("no NVTX range matched " + range_like)
    ws, we, wname = ranges[0][0], ranges[0][1], ranges[0][2]
    dur_ms = (we - ws) / 1e6

    c.execute(
        "select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on "
        "k.demangledName=s.id where k.end > ? and k.start < ? order by k.start",
        (ws, we))
    kernels = [r for r in c.fetchall()]
    busy = sum((min(e, we) - max(s, ws)) for s, e, _ in kernels) / 1e6

    # top kernels by time inside window
    agg = {}
    for s, e, n in kernels:
        d = (min(e, we) - max(s, ws)) / 1e6
        a = agg.setdefault(n, [0.0, 0])
        a[0] += d
        a[1] += 1
    top = sorted(((n, v[0], v[1]) for n, v in agg.items()),
                 key=lambda x: -x[1])[:25]

    # gaps between consecutive kernel intervals
    gaps = []
    prev_end = ws
    prev_name = None
    for s, e, n in kernels:
        if s > prev_end:
            g = (s - prev_end) / 1e6
            if g >= gap_ms:
                gaps.append({
                    "t_ms": round((prev_end - ws) / 1e6, 3),
                    "gap_ms": round(g, 3),
                    "before": prev_name,
                    "after": n
                })
        prev_end = max(prev_end, e)
        prev_name = n
    if we > prev_end:
        g = (we - prev_end) / 1e6
        if g >= gap_ms:
            gaps.append({
                "t_ms": round((prev_end - ws) / 1e6, 3),
                "gap_ms": round(g, 3),
                "before": prev_name,
                "after": None
            })
    gaps.sort(key=lambda x: -x["gap_ms"])

    # busy timeline bins
    nb = int(dur_ms / bin_ms) + 1
    bins = [0.0] * nb
    for s, e, n in kernels:
        s2, e2 = max(s, ws), min(e, we)
        i0, i1 = int((s2 - ws) / 1e6 / bin_ms), int((e2 - ws) / 1e6 / bin_ms)
        for i in range(i0, min(i1, nb - 1) + 1):
            lo = ws + i * bin_ms * 1e6
            hi = lo + bin_ms * 1e6
            bins[i] += max(0.0, (min(e2, hi) - max(s2, lo))) / 1e6
    bins = [round(min(100.0, b / bin_ms * 100.0), 2) for b in bins]

    # GPU metric counters inside window
    c.execute("select metricId, metricName from TARGET_INFO_GPU_METRICS")
    names = dict(c.fetchall())
    c.execute(
        "select timestamp, metricId, value from GPU_METRICS where timestamp >= ? and timestamp <= ?",
        (ws, we))
    vals = {}
    for ts, mid, v in c.fetchall():
        if v is None:
            continue
        vals.setdefault(mid, []).append(v)
    gm = {}
    for mid, arr in vals.items():
        nm = names.get(mid, str(mid))
        gm[nm] = {
            "mean": round(statistics.fmean(arr), 3),
            "max": round(max(arr), 3),
            "min": round(min(arr), 3),
            "n": len(arr)
        }

    # NVTX sub-ranges inside window
    c.execute(
        "select start,end,text from NVTX_EVENTS where end is not null and text is not null and "
        "start >= ? and end <= ? and text not like ? order by start",
        (ws, we, range_like))
    inner = [{
        "t_ms": round((s - ws) / 1e6, 3),
        "dur_ms": round((e - s) / 1e6, 3),
        "name": t.strip()
    } for s, e, t in c.fetchall()]
    inner_agg = {}
    for r in inner:
        a = inner_agg.setdefault(r["name"], [0.0, 0])
        a[0] += r["dur_ms"]
        a[1] += 1

    out = {
        "db": db_path,
        "range": wname,
        "window": {
            "start_ms": round(ws / 1e6, 3),
            "end_ms": round(we / 1e6, 3),
            "dur_ms": round(dur_ms, 3)
        },
        "kernels": {
            "count": len(kernels),
            "busy_ms": round(busy, 3),
            "util_pct": round(busy / dur_ms * 100, 2),
            "top": [{
                "name": n,
                "ms": round(d, 3),
                "count": k
            } for n, d, k in top]
        },
        "gaps": {
            "threshold_ms": gap_ms,
            "count": len(gaps),
            "total_ms": round(sum(g["gap_ms"] for g in gaps), 3),
            "top": gaps[:40]
        },
        "bins_ms": bin_ms,
        "bins_util_pct": bins,
        "gpu_metrics": gm,
        "inner_ranges": {
            "count": len(inner),
            "agg": {
                k: {
                    "total_ms": round(v[0], 3),
                    "count": v[1]
                }
                for k, v in inner_agg.items()
            }
        },
        "inner_ranges_list": inner[:200]
    }
    json.dump(out, open(out_json, "w"), indent=1)
    print("window", out["window"], "kernels", out["kernels"]["count"], "util%",
          out["kernels"]["util_pct"], "gap_ms", out["gaps"]["total_ms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("db", help="nsys sqlite export")
    parser.add_argument(
        "--range",
        dest="range_like",
        required=True,
        help="NVTX range name; planner: 'QWEN_DRIVE_SAMPLE_TRAJECTORY[BS=1]', "
        "perception: 'QWEN_DRIVE_PERCEPTION'")
    parser.add_argument("-o", "--output", required=True, help="output JSON")
    parser.add_argument("--bin-ms",
                        type=float,
                        default=10.0,
                        help="busy-timeline bin width in ms (default: 10)")
    parser.add_argument("--gap-ms",
                        type=float,
                        default=0.5,
                        help="report gaps at least this long (default: 0.5)")
    args = parser.parse_args()
    analyze(args.db, args.range_like, args.output, args.bin_ms, args.gap_ms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
