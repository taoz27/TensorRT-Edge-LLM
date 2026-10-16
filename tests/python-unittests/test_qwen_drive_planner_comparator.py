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
"""The Qwen-Drive trajectory comparator must judge every batch entry alone."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

_COMPARATOR = (Path(__file__).resolve().parents[2] / "examples" / "accuracy" /
               "scripts" / "compare_qwen_drive_trajectories.py")


def _score(tmp_path, reference, actual):
    np.save(tmp_path / "ref.npy", reference)
    (tmp_path / "act.json").write_text(
        json.dumps({
            "responses": [{
                "output_planning_trajectory": entry.tolist()
            } for entry in actual]
        }))
    done = subprocess.run([
        sys.executable,
        str(_COMPARATOR),
        "--reference",
        str(tmp_path / "ref.npy"),
        "--actual",
        str(tmp_path / "act.json"),
    ],
                          capture_output=True,
                          text=True,
                          check=False)
    return done.returncode, done.stdout


def _traj(seed):
    rng = np.random.RandomState(seed)
    xy = rng.randn(50, 2).cumsum(axis=0) * 0.05
    heading = rng.randn(50) * 0.01
    return np.concatenate([xy, heading[:, None]], axis=-1)


def test_a_bad_second_entry_is_not_diluted_by_a_good_first(tmp_path):
    """Averaging over the batch would hide the bad entry; the gate is worst-of."""
    reference = _traj(0)[None]
    wrong = _traj(0)[None].copy()
    wrong[0, :, 0] += 5.0
    code, out = _score(tmp_path, reference, np.concatenate([reference, wrong]))
    assert code == 1, out
    assert "FAIL" in out
    assert "worst entry 1" in out


def test_a_single_entry_passes(tmp_path):
    reference = _traj(1)
    code, out = _score(tmp_path, reference, reference[None])
    assert code == 0, out
    assert "PASS" in out


def test_every_entry_must_clear_the_heading_ceiling(tmp_path):
    """Entry 0 exact on xy, entry 1 over the heading band but within xy."""
    reference = _traj(2)[None]
    over = _traj(2)[None].copy()
    over[0, :, 2] += 0.05
    code, out = _score(tmp_path, reference, np.concatenate([reference, over]))
    assert code == 1, out
    assert "FAIL" in out
    assert "QDRIVE_MAXABS_HEADING=0.05000" in out


def test_non_finite_entries_fail(tmp_path):
    reference = _traj(3)
    nan = reference.copy()
    nan[10, 0] = np.nan
    code, out = _score(tmp_path, reference, nan[None])
    assert code == 1, out
    assert "non-finite" in out


def test_shape_mismatch_fails(tmp_path):
    reference = _traj(4)
    short = reference[:10]
    code, out = _score(tmp_path, reference, short[None])
    assert code == 1, out
    assert "FAIL shape" in out
