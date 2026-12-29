"""Tests for wall-time throughput reporting in evaluation/scripts/load_test.py."""
from __future__ import annotations
import importlib.util
import pathlib

LOAD_TEST_PATH = pathlib.Path(__file__).resolve().parents[1] / "evaluation" / "scripts" / "load_test.py"
_spec = importlib.util.spec_from_file_location("load_test_mod", LOAD_TEST_PATH)
load_test = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(load_test)


def test_throughput_uses_wall_time_not_nominal_seconds():
    # Simulate 640 served 200s over 8 nominal seconds that actually took 18.49s wall time.
    # Only 200 of those finished within 250 ms of scheduled time, and 40 were degraded.
    lat_served = [100.0] * 200 + [400.0] * 440
    tp = load_test.compute_throughput(
        lat_served=lat_served,
        http_200=640,
        degraded=40,
        good_250=200,
        wall_s=18.49,
        nominal_s=8.0,
        deadline_ms=250.0,
    )
    assert tp["served_rps"] == round(640 / 18.49, 2)
    assert tp["goodput_rps"] == round(200 / 18.49, 2)
    assert tp["non_degraded_200_rps"] == round(600 / 18.49, 2)
    assert tp["good_250_count"] == 200
    assert tp["goodput_deadline_ms"] == 250.0
    # Legacy nominal-seconds calculations are preserved under clearly distinct names.
    assert tp["legacy_served_per_nominal_s"] == round(640 / 8.0, 2)
    assert tp["legacy_goodput_per_nominal_s"] == round(600 / 8.0, 2)


def test_throughput_excludes_slow_and_degraded_from_goodput():
    tp = load_test.compute_throughput(
        lat_served=[50.0, 249.9, 250.1, 900.0],
        http_200=4,
        degraded=1,
        good_250=2,
        wall_s=2.0,
        nominal_s=1.0,
    )
    assert tp["served_rps"] == 2.0
    assert tp["goodput_rps"] == 1.0
    assert tp["legacy_served_per_nominal_s"] == 4.0
    assert tp["legacy_goodput_per_nominal_s"] == 3.0
