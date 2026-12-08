# Author: pstefanou12@
"""Tests for the fit-time benchmark."""

import json

from tools import benchmark


def test_every_estimator_has_a_case():
    names = [cls.__name__ for cls in benchmark.discover()]
    assert names, "discovery found no estimator"
    assert benchmark.missing_cases(names) == ([], [])


def test_compare_flags_only_fits_over_the_slowdown():
    new = {
        "Fast": {"seconds": 1.0, "steps": 10, "seconds_per_step": 0.1},
        "Slow": {"seconds": 3.0, "steps": None, "seconds_per_step": None},
        "New": {"seconds": 1.0, "steps": 1, "seconds_per_step": 1.0},
    }
    old = {"Fast": {"seconds": 1.0}, "Slow": {"seconds": 1.0}}
    ratios = benchmark.compare(new, old)
    assert ratios == {"Fast": 1.0, "Slow": 3.0, "New": None}
    rows = benchmark.table(new, ratios).splitlines()
    assert rows[2].startswith("| Slow |") and "**SLOWER**" in rows[2]
    assert not any("SLOWER" in row for row in rows[3:])


def test_hot_frames_keep_only_the_timed_fit(tmp_path):
    frames = [
        {"name": "<module>", "file": "tools/benchmark.py"},
        {"name": "_timed_fit", "file": "tools/benchmark.py"},
        {"name": "sample", "file": "delphi/sampling/rejection.py"},
        {"name": "build", "file": "tools/benchmark_cases.py"},
    ]
    profile = {
        "shared": {"frames": frames},
        "profiles": [
            {
                "samples": [[0, 1, 2], [0, 1, 2], [0, 1], [0, 3]],
                "weights": [0.01, 0.01, 0.01, 0.05],
            }
        ],
    }
    path = tmp_path / "fit.speedscope.json"
    path.write_text(json.dumps(profile))
    hot = benchmark.hot_frames(path)
    assert hot["self"][0] == ["sample (delphi/sampling/rejection.py)", 0.667]
    assert hot["cumulative"] == [["sample (delphi/sampling/rejection.py)", 0.667]]
