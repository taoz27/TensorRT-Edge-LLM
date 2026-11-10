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
"""Collect the ncu CSV exports of the L3 step into one JSON file.

Input directories are the `--page raw --csv` outputs written by run_ncu.sh
(`<dir>/ncu_<tag>.csv`). The kernel tag is the file name without the `ncu_` prefix
and the `.csv` suffix, which is what gen_report.py keys its L3 tables on.
"""
import argparse
import csv
import glob
import json
import os
import sys

WANT = [
    "Kernel Name",
    "Block Size",
    "Grid Size",
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "smsp__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed",
    "smsp__inst_executed_pipe_tensor.sum",
    "lts__t_bytes.sum",
    "launch__registers_per_thread",
    "launch__waves_per_multiprocessor",
    "launch__occupancy_limit_registers",
    "launch__occupancy_limit_warps",
    "launch__shared_mem_per_block_allocated",
]


def parse_csv(path):
    # ncu prefixes its log file with the profiling banner; the CSV starts at the first quoted line.
    lines = [
        line for line in open(path, encoding="utf-8",
                              errors="replace").read().splitlines()
        if line.startswith('"')
    ]
    if not lines:
        return {"file": path, "rows": [], "missing": WANT}
    reader = csv.reader(lines)
    header = next(reader)
    next(reader)  # units row
    idx = {name: header.index(name) for name in WANT if name in header}
    rows = []
    for row in reader:
        if not row or row[0] == "":
            continue
        rows.append({name: row[i] for name, i in idx.items()})
    return {
        "file": path,
        "rows": rows,
        "missing": [name for name in WANT if name not in header]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dirs",
                        nargs="+",
                        help="directories holding ncu_<tag>.csv")
    parser.add_argument("-o", "--output", required=True, help="output JSON")
    args = parser.parse_args()

    out = {}
    for directory in args.dirs:
        for path in sorted(glob.glob(os.path.join(directory, "ncu_*.csv"))):
            tag = os.path.basename(path)[len("ncu_"):-len(".csv")]
            out[tag] = parse_csv(path)
    if not out:
        raise SystemExit("no ncu_*.csv found in " + " ".join(args.dirs))

    json.dump(out, open(args.output, "w"), indent=1)
    for tag, v in out.items():
        print("=" * 20, tag, "missing:", v["missing"])
        for r in v["rows"]:
            dur = float(r["gpu__time_duration.sum"]) / 1e6
            l2 = float(r["lts__t_bytes.sum"]) / 1e6
            print(
                f"  {r['Kernel Name'][:60]:60s} t={dur:8.3f}ms "
                f"sm={r['sm__throughput.avg.pct_of_peak_sustained_elapsed']:>5}% "
                f"mem={r['gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed']:>5}% "
                f"occ={r['sm__warps_active.avg.pct_of_peak_sustained_active']:>5}% "
                f"ten={r['sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed']:>4}% "
                f"fma={r['smsp__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed']:>5}% "
                f"l2={l2:7.1f}MB grid={r['Grid Size']} regs={r['launch__registers_per_thread']} "
                f"waves={r['launch__waves_per_multiprocessor']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
