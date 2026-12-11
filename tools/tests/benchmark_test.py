# Author: pstefanou12@
"""Tests for the test-timing tool and the flame graph paths."""

import json
import pathlib

import pytest

from delphi.base import errors
from tools import benchmark, profile_tests


def _report(path: pathlib.Path, cases: str) -> str:
    path.write_text(
        f'<testsuites><testsuite name="pytest">{cases}</testsuite></testsuites>'
    )
    return str(path)


def _summary(tmp_path: pathlib.Path, name: str, cases: str) -> str:
    out = tmp_path / f"{name}.json"
    benchmark.summarize(_report(tmp_path / f"{name}.xml", cases), out=str(out))
    return str(out)


def test_summarize_sums_modules_and_skips_skipped_tests(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "abc")
    shard_one = _report(
        tmp_path / "one.xml",
        '<testcase classname="pkg.tests.a_test" name="test_x" time="1.5"/>'
        '<testcase classname="pkg.tests.a_test.TestA" name="test_y" time="0.5"/>'
        '<testcase classname="pkg.tests.a_test" name="test_s" time="0.0">'
        "<skipped/></testcase>",
    )
    shard_two = _report(
        tmp_path / "two.xml",
        '<testcase classname="pkg.tests.b_test" name="test_z" time="2.0"/>',
    )
    out = tmp_path / "results.json"
    benchmark.summarize(shard_one, shard_two, out=str(out))
    results = json.loads(out.read_text())
    assert results["modules"] == {
        "pkg.tests.a_test": 2.0,
        "pkg.tests.b_test": 2.0,
    }
    assert set(results["tests"]) == {
        "pkg.tests.a_test::test_x",
        "pkg.tests.a_test.TestA::test_y",
        "pkg.tests.b_test::test_z",
    }
    assert results["seconds"] == 4.0
    assert results["environment"]["commit"] == "abc"
    assert "pkg.tests.a_test" in benchmark.table(str(out))


def test_summarize_raises_without_tests(tmp_path):
    with pytest.raises(errors.ProfilingError):
        benchmark.summarize(
            _report(tmp_path / "empty.xml", ""), out=str(tmp_path / "r.json")
        )
    with pytest.raises(errors.ProfilingError):
        benchmark.summarize(str(tmp_path / "missing.xml"))


def test_compare_flags_slow_modules_and_lists_test_changes(tmp_path):
    old = _summary(
        tmp_path,
        "old",
        '<testcase classname="m.fast_test" name="test_a" time="2.0"/>'
        '<testcase classname="m.slow_test" name="test_b" time="1.0"/>'
        '<testcase classname="m.tiny_test" name="test_c" time="0.1"/>'
        '<testcase classname="m.gone_test" name="test_d" time="1.0"/>',
    )
    new = _summary(
        tmp_path,
        "new",
        '<testcase classname="m.fast_test" name="test_a" time="2.0"/>'
        '<testcase classname="m.slow_test" name="test_b" time="3.0"/>'
        '<testcase classname="m.tiny_test" name="test_c" time="0.5"/>'
        '<testcase classname="m.new_test" name="test_e" time="1.0"/>',
    )
    rows = {
        line.split("`")[1]: line
        for line in benchmark.compare(old, new).splitlines()
        if line.startswith("| `")
    }
    assert "**SLOWER**" in rows["m.slow_test"]
    # Five times slower, but too short to time reliably.
    assert "SLOWER" not in rows["m.tiny_test"]
    assert "SLOWER" not in rows["m.fast_test"]
    assert rows["m.new_test"].endswith("| new |")
    assert rows["m.gone_test"].endswith("| removed |")
    report = benchmark.compare(old, new)
    assert "- `m.new_test::test_e`" in report
    assert "- `m.gone_test::test_d`" in report


def test_profile_tests_names_graphs_by_dotted_module(tmp_path):
    modules = profile_tests.find_test_modules(["tools/tests"])
    assert profile_tests.ROOT / "tools/tests/benchmark_test.py" in modules
    path = profile_tests.output_path(modules[0], tmp_path, "svg")
    assert path == tmp_path / "tools.tests.benchmark_test.svg"
    with pytest.raises(errors.ProfilingError):
        profile_tests.find_test_modules(["no/such/path"])
