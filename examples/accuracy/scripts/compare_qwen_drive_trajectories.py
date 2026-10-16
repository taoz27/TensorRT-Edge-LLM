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
"""Score Qwen-Drive planning trajectories against a golden reference.

The reference is the official ``generate_trajectory`` output: waypoints in
ego-local metres/radians, shape ``(samples, 50, 3)`` with per-point
``(x, y, heading)``. The actual side is the ``action_inference`` response JSON
(``responses[i].output_planning_trajectory``). A fixed-noise reference makes
this a numerical-parity gate, not a task-success gate.
"""
import argparse
import json
import sys

import numpy as np

# Trajectory parity band from the Phase B validation plan: the TRT engine and
# the PyTorch reference agree within 1.0 m end-to-end on x/y and 0.01 rad on
# heading when the planner noise is injected identically on both sides.
XY_CEILING = 1.0
HEADING_CEILING = 0.01


def _wrap_angle(phi):
    return np.arctan2(np.sin(phi), np.cos(phi))


def read_reference(path):
    """Golden trajectories from .npy: (S, 50, 3) or (50, 3)."""
    traj = np.load(path).astype(np.float64)
    if traj.ndim == 2:
        traj = traj[None]
    if traj.ndim != 3 or traj.shape[1:] != (50, 3):
        raise ValueError(
            f"{path}: expected (samples, 50, 3) or (50, 3), got {traj.shape}")
    return traj


def read_actual(path, field="output_planning_trajectory"):
    """Trajectories from the action_inference response JSON."""
    with open(path) as handle:
        response = json.load(handle)
    if "responses" not in response:
        raise ValueError(
            f"{path}: no \"responses\"; it holds {sorted(response)}")
    entries = []
    for i, resp in enumerate(response["responses"]):
        if field not in resp or not resp[field]:
            raise ValueError(f"{path}: response {i} has no \"{field}\"")
        entries.append(np.asarray(resp[field], dtype=np.float64))
    shapes = {tuple(e.shape) for e in entries}
    if len(shapes) != 1:
        raise ValueError(f"{path}: inconsistent trajectory shapes {shapes}")
    actual = np.stack(entries)
    if actual.ndim == 2:
        actual = actual[None]
    return actual


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",
                        required=True,
                        help="golden .npy: (samples, 50, 3) or (50, 3)")
    parser.add_argument("--actual",
                        required=True,
                        help="action_inference --output JSON")
    parser.add_argument("--json-field",
                        default="output_planning_trajectory",
                        help="trajectory field in the response JSON")
    parser.add_argument("--xy-ceiling", type=float, default=XY_CEILING)
    parser.add_argument("--heading-ceiling",
                        type=float,
                        default=HEADING_CEILING)
    args = parser.parse_args()

    reference = read_reference(args.reference)
    actual = read_actual(args.actual, args.json_field)

    if actual.shape[1:] != reference.shape[1:]:
        print(f"FAIL shape {actual.shape} against reference {reference.shape}")
        return 1
    if not np.isfinite(actual).all():
        print(f"FAIL {int((~np.isfinite(actual)).sum())} non-finite elements")
        return 1

    # Broadcast a single golden sample to every batch entry: each entry must
    # clear the band on its own, worst-of wins.
    per_entry_xy = []
    per_entry_heading = []
    for entry in actual:
        ref = reference[min(len(per_entry_xy), reference.shape[0] - 1)]
        dxy = np.abs(entry[..., :2] - ref[..., :2])
        dheading = np.abs(_wrap_angle(entry[..., 2] - ref[..., 2]))
        per_entry_xy.append(float(dxy.max()))
        per_entry_heading.append(float(dheading.max()))
    max_xy = max(per_entry_xy)
    max_heading = max(per_entry_heading)
    worst = int(np.argmax(per_entry_xy))
    ok = max_xy <= args.xy_ceiling and max_heading <= args.heading_ceiling

    print(f"entries      {len(per_entry_xy)}")
    print(f"shape        {actual.shape}")
    print(f"max abs xy   {max_xy:.5f} m  (ceiling {args.xy_ceiling} m, "
          f"worst entry {worst})")
    print(f"max heading  {max_heading:.5f} rad  (ceiling "
          f"{args.heading_ceiling} rad)")
    # Stable keys: accuracy.py greps QDRIVE_MAXABS_XY / QDRIVE_MAXABS_HEADING.
    print(f"QDRIVE_MAXABS_XY={max_xy:.5f}")
    print(f"QDRIVE_MAXABS_HEADING={max_heading:.5f}")
    print(f"QDRIVE_ENTRIES={len(per_entry_xy)}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
